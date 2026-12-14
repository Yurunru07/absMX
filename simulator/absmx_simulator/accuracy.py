"""Optional local-model end-to-end perplexity backend."""

from __future__ import annotations

import json
import math
import os
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import torch

from .numeric import (
    fixed_adc_linear,
    fixed_adc_output_error,
    full_swing_fake_quantize,
    full_swing_integer_quantize,
    mode_maps_from_importance,
    mxint8_fake_quantize,
    mxint8_integer_quantize,
    weight_exponent_profile,
)
from .scheduler import Policy


def _load_texts(path: str | Path, limit: int | None) -> List[str]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Accuracy text file not found: {path}")
    if path.suffix.lower() == ".jsonl":
        with path.open(encoding="utf-8-sig") as handle:
            data = [json.loads(line) for line in handle if line.strip()]
        texts = [item if isinstance(item, str) else item.get("text", "") for item in data]
    elif path.suffix.lower() == ".json":
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        if isinstance(data, dict):
            for key in ("texts", "samples", "data"):
                if isinstance(data.get(key), list):
                    data = data[key]
                    break
        if not isinstance(data, list):
            raise ValueError("JSON text input must be a list or contain texts/samples/data list")
        texts = [item if isinstance(item, str) else item.get("text", "") for item in data]
    else:
        texts = path.read_text(encoding="utf-8").splitlines()
    return [text for text in texts if isinstance(text, str) and text.strip()][:limit]


def _select_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return device


def _select_dtype(name: str, device: torch.device) -> torch.dtype:
    if name == "auto":
        return torch.float16 if device.type == "cuda" else torch.float32
    mapping = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    if name not in mapping:
        raise ValueError(f"Unsupported dtype {name}; choose auto/float32/float16/bfloat16")
    if device.type == "cpu" and mapping[name] == torch.float16:
        raise ValueError("float16 CPU inference is not supported reliably; use float32 or bfloat16")
    return mapping[name]


def _is_selected_linear(name: str, module: torch.nn.Module, scope: str) -> bool:
    if not isinstance(module, torch.nn.Linear):
        return False
    if scope == "all":
        return True
    return ffn_kind(name) is not None


def ffn_kind(name: str) -> str | None:
    layer = name.lower().rsplit(".", 1)[-1]
    if layer in {"fc1", "gate_proj", "up_proj"}:
        return "fc1"
    if layer in {"fc2", "down_proj"}:
        return "fc2"
    return None


def _perplexity(
    model: torch.nn.Module,
    tokenizer: Any,
    texts: Iterable[str],
    max_length: int,
    device: torch.device,
) -> Dict[str, float | int]:
    model.eval()
    total_nll = 0.0
    total_tokens = 0
    evaluated = 0
    start = time.perf_counter()
    with torch.inference_mode():
        for text in texts:
            encoded = tokenizer(
                text,
                return_tensors="pt",
                max_length=max_length,
                truncation=True,
                padding=False,
            )
            input_ids = encoded["input_ids"].to(device)
            attention_mask = encoded.get("attention_mask")
            if attention_mask is not None:
                attention_mask = attention_mask.to(device)
            if input_ids.shape[1] < 2:
                continue
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=input_ids,
                use_cache=False,
            )
            tokens = int(input_ids.shape[1] - 1)
            total_nll += float(outputs.loss.item()) * tokens
            total_tokens += tokens
            evaluated += 1
    mean_nll = total_nll / total_tokens if total_tokens else float("inf")
    return {
        "perplexity": math.exp(mean_nll) if math.isfinite(mean_nll) else float("inf"),
        "mean_nll": mean_nll,
        "prediction_tokens": total_tokens,
        "samples": evaluated,
        "elapsed_s": time.perf_counter() - start,
    }


class AccuracyHooks:
    """Register scheduled MXINT8 hooks with optional per-digit fixed-ADC execution."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.policy = Policy(config["policy"])
        self.block_size = int(config["hardware"]["mx_block_size"])
        self.policy_mode = config["accuracy"]["policy_mode"]
        self.scope = config["accuracy"]["scope"]
        self.reduction = config["accuracy"]["weight_importance_reduction"]
        self.inject_adc = bool(config["accuracy"]["inject_fixed_adc_error"])
        self.adc_numeric_model = str(config["accuracy"]["adc_numeric_model"])
        self.quantize_weights = bool(config["accuracy"]["quantize_weights"])
        self.weight_encoding = str(config["accuracy"]["weight_encoding"])
        self.handles: List[Any] = []
        self.precision_blocks: Counter[int] = Counter()
        self.layer_precision_blocks: Dict[str, Counter[int]] = {}
        self.mode_blocks: Counter[str] = Counter()
        self.layer_mode_blocks: Dict[str, Counter[str]] = {}
        self.runtime_context: Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self.adc_totals: Counter[str] = Counter()
        self.selected_layers: List[str] = []

        if self.policy_mode == "default_precision" and len(self.policy.default_modes) != 1:
            raise ValueError(
                "The model backend requires one default mode for default_precision; "
                "use accuracy.policy_mode=importance_rules for block-wise scheduling."
            )

    def _pre_hook(self, profile: torch.Tensor, layer_name: str):
        default_precision = self.policy.default_modes[0].precision_bits
        default_digit = self.policy.default_modes[0].digit_bits
        layer_counter = self.layer_precision_blocks.setdefault(layer_name, Counter())
        layer_mode_counter = self.layer_mode_blocks.setdefault(layer_name, Counter())

        def record_modes(precision: torch.Tensor, digit: torch.Tensor) -> None:
            # The mode alphabet is tiny (admission-only: p in {0,8}, r = 4).
            # Counting via masks avoids a row-wise unique over multi-million
            # element maps, which dominated runtime before.
            p_values = torch.unique(precision).tolist()
            r_values = torch.unique(digit).tolist()
            for p_value in p_values:
                p_mask = precision == p_value
                for r_value in r_values:
                    count_value = int(((digit == r_value) & p_mask).sum().item())
                    if not count_value:
                        continue
                    key = f"p{int(p_value)}_r{int(r_value)}"
                    self.mode_blocks[key] += count_value
                    layer_mode_counter[key] += count_value
                    self.precision_blocks[int(p_value)] += count_value
                    layer_counter[int(p_value)] += count_value

        def hook(module: torch.nn.Module, args: Tuple[Any, ...]):
            if not args or not torch.is_tensor(args[0]):
                return None
            activation = args[0]
            if activation.shape[-1] % self.block_size != 0:
                # The numeric kernel supports padding, but the calibrated macro mapping
                # and OPT FFN dimensions are multiples of 32. Keep unexpected layers safe.
                return None
            if self.policy_mode == "importance_rules":
                _, activation_exp, _, _ = mxint8_integer_quantize(activation, self.block_size)
                precision, digit, _ = mode_maps_from_importance(
                    activation_exp, profile, self.policy
                )
                # Per-output admission decisions cannot be applied by
                # zeroing the shared activation tensor in the pre-hook.  Keep
                # one full MXINT8 activation copy and apply each output's mask
                # inside fixed_adc_linear using [vector, output, block] masks.
                quantized, _ = mxint8_fake_quantize(activation, 8, self.block_size)
            else:
                quantized, meta = mxint8_fake_quantize(
                    activation, default_precision, self.block_size
                )
                exponents = meta["exponents"]
                precision = torch.full_like(exponents, default_precision, dtype=torch.int32)
                digit = torch.full_like(exponents, default_digit, dtype=torch.int32)
            record_modes(precision, digit)
            self.runtime_context[id(module)] = (quantized, precision, digit)
            return (quantized,) + tuple(args[1:])

        return hook

    @staticmethod
    def _surrogate_post_hook(module: torch.nn.Module, args: Tuple[Any, ...], output: Any):
        if torch.is_tensor(output):
            return fixed_adc_output_error(output)
        return output

    def _fixed_adc(self, activation, bias, precision, digit, weight_q, weight_scales,
                   *, dual_offset=False, collect_adc_stats=True, operator=None,
                   known_binary_admission=False):
        from .cim_attention_numeric import ATTENTION_MATMUL_KINDS

        adc = self.config["fixed_adc_model"]
        apply_errors = operator not in ATTENTION_MATMUL_KINDS or adc["attention_hardware_errors"]
        profile = adc["attention_calibration"].get(operator) if apply_errors else None
        if profile:
            adc = {**adc, **profile}
        return fixed_adc_linear(
            activation,
            None,
            bias,
            precision_bits=precision,
            digit_bits=digit,
            block_size=self.block_size,
            adc_bits=int(self.config["hardware"]["fixed_adc_bits"]),
            input_mapping=str(adc["input_mapping"]),
            full_scale_fraction=float(adc["full_scale_fraction"]),
            transfer_model=str(adc["transfer_model"]) if apply_errors else "ideal",
            paper_sndr_db=float(adc["paper_sndr_db"]),
            inject_nonideality=apply_errors and (
                self.inject_adc
                or adc["nonideality_model"] == "existing_probabilistic"
            ),
            weight_q=weight_q,
            weight_scales=weight_scales,
            mbs_sigma_fraction=(
                float(adc["mbs_sigma_full_scale_fraction"])
                if apply_errors and adc["mbs_error_enabled"] else 0.0
            ),
            sc_stream_length=(
                int(adc["sc_stream_length"]) if apply_errors and adc["sc_stream_enabled"] else 0
            ),
            sc_field_bits=int(adc["sc_field_bits"]),
            vector_chunk=int(self.config["accuracy"]["vector_chunk"]),
            dual_offset=dual_offset,
            collect_adc_stats=collect_adc_stats,
            known_binary_admission=known_binary_admission,
        )

    def _exact_post_hook(self, weight_q: torch.Tensor, weight_scales: torch.Tensor):
        def hook(module: torch.nn.Module, args: Tuple[Any, ...], output: Any):
            context = self.runtime_context.pop(id(module), None)
            if context is None:
                return output
            activation, precision, digit = context
            result, stats = self._fixed_adc(
                activation, module.bias, precision, digit, weight_q, weight_scales
            )
            for key in (
                "adc_conversions",
                "adc_saturation_count",
                "adc_abs_code_sum",
                "adc_code_count",
                "partial_signal_sq_sum",
                "partial_error_sq_sum",
            ):
                self.adc_totals[key] += float(stats[key])
            return result.to(dtype=output.dtype) if torch.is_tensor(output) else result

        return hook

    def register(self, model: torch.nn.Module) -> None:
        if (
            self.policy_mode == "importance_rules"
            and self.reduction == "none"
            and self.adc_numeric_model != "per_digit_fixed6"
        ):
            raise ValueError(
                "Exact per-output importance scheduling requires "
                "accuracy.adc_numeric_model=per_digit_fixed6"
            )
        with torch.no_grad():
            for name, module in model.named_modules():
                if not _is_selected_linear(name, module, self.scope):
                    continue
                profile = weight_exponent_profile(
                    module.weight.detach(),
                    self.block_size,
                    self.reduction,
                    self.weight_encoding,
                ).cpu()
                if self.weight_encoding == "full_swing_exact":
                    weight_q_int, _, weight_scales, _ = full_swing_integer_quantize(
                        module.weight.detach(), self.block_size
                    )
                else:
                    weight_q_int, _, weight_scales, _ = mxint8_integer_quantize(
                        module.weight.detach(), self.block_size
                    )
                if self.quantize_weights:
                    if self.weight_encoding == "full_swing_exact":
                        weight_q, _ = full_swing_fake_quantize(
                            module.weight.detach(), 8, self.block_size
                        )
                    else:
                        weight_q, _ = mxint8_fake_quantize(
                            module.weight.detach(), 8, self.block_size
                        )
                    module.weight.copy_(weight_q)
                self.handles.append(module.register_forward_pre_hook(self._pre_hook(profile, name)))
                if self.adc_numeric_model == "per_digit_fixed6":
                    self.handles.append(
                        module.register_forward_hook(
                            self._exact_post_hook(weight_q_int, weight_scales)
                        )
                    )
                elif self.inject_adc:
                    self.handles.append(module.register_forward_hook(self._surrogate_post_hook))
                self.selected_layers.append(name)

    def remove(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.runtime_context.clear()

    def stats(self) -> Dict[str, Any]:
        total = sum(self.precision_blocks.values())
        code_count = float(self.adc_totals["adc_code_count"])
        code_max = float((1 << (int(self.config["hardware"]["fixed_adc_bits"]) - 1)) - 1)
        error_sq = float(self.adc_totals["partial_error_sq_sum"])
        signal_sq = float(self.adc_totals["partial_signal_sq_sum"])
        return {
            "selected_linear_layers": len(self.selected_layers),
            "precision_block_counts": dict(sorted(self.precision_blocks.items())),
            "precision_block_fractions": {
                str(bits): count / total if total else 0.0
                for bits, count in sorted(self.precision_blocks.items())
            },
            "layer_precision_block_counts": {
                name: dict(sorted(counter.items()))
                for name, counter in self.layer_precision_blocks.items()
            },
            "mode_block_counts": dict(sorted(self.mode_blocks.items())),
            "mode_block_fractions": {
                mode: count / total if total else 0.0
                for mode, count in sorted(self.mode_blocks.items())
            },
            "layer_mode_block_counts": {
                name: dict(sorted(counter.items()))
                for name, counter in self.layer_mode_blocks.items()
            },
            "fixed_adc_stats": {
                "adc_conversions": float(self.adc_totals["adc_conversions"]),
                "saturation_rate": (
                    float(self.adc_totals["adc_saturation_count"]) / code_count
                    if code_count else 0.0
                ),
                "code_utilization": (
                    float(self.adc_totals["adc_abs_code_sum"]) / (code_count * code_max)
                    if code_count else 0.0
                ),
                "partial_adc_sqnr_db": (
                    10.0 * math.log10(max(signal_sq, 1e-30) / error_sq)
                    if error_sq else float("inf")
                ),
                "input_mapping": self.config["fixed_adc_model"]["input_mapping"],
                "full_scale_fraction": self.config["fixed_adc_model"]["full_scale_fraction"],
                "transfer_model": self.config["fixed_adc_model"]["transfer_model"],
                "paper_sndr_db": self.config["fixed_adc_model"]["paper_sndr_db"],
                "saturation_modeled": (
                    self.config["fixed_adc_model"]["transfer_model"]
                    == "fixed_range_quantizer"
                ),
            },
            "schedule_granularity": (
                "per-output-channel input block"
                if self.policy_mode == "importance_rules" and self.reduction == "none"
                else "output-collapsed activation block"
            ),
            "controller_group_size_input_blocks": self.policy.group_size_blocks,
            "total_scheduled_output_blocks": total,
            # Backward-compatible field name retained for existing report readers.
            "total_scheduled_activation_blocks": total,
        }


def run_accuracy(config: Dict[str, Any]) -> Dict[str, Any]:
    """Evaluate local OPT perplexity before and after MX-aware fake quantization."""

    accuracy = config["accuracy"]
    if not accuracy.get("model_dir"):
        raise ValueError("accuracy.model_dir is required for the model backend")
    if not accuracy.get("text_file"):
        raise ValueError("accuracy.text_file is required for the model backend")

    # Keep all Hugging Face state local and force offline operation. The model and
    # text are user-provided local artifacts; no manuscript information is sent out.
    local_cache = Path(__file__).resolve().parent / ".hf_cache"
    os.environ.setdefault("HF_HOME", str(local_cache))
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    # Imports are local so analytic-only use does not require Transformers startup.
    from transformers import AutoModelForCausalLM, AutoTokenizer

    seed = int(accuracy["seed"])
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    model_dir = Path(accuracy["model_dir"])
    texts = _load_texts(accuracy["text_file"], int(accuracy["max_samples"]))
    if not texts:
        raise ValueError("No usable accuracy samples were loaded")
    device = _select_device(str(accuracy["device"]))
    dtype = _select_dtype(str(accuracy["dtype"]), device)

    load_start = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir),
        local_files_only=True,
        torch_dtype=dtype,
    )
    model.to(device)
    model.eval()
    load_elapsed = time.perf_counter() - load_start

    baseline = None
    if bool(accuracy["run_baseline"]):
        baseline = _perplexity(
            model, tokenizer, texts, int(accuracy["max_length"]), device
        )

    hooks = AccuracyHooks(config)
    hooks.register(model)
    try:
        scheduled = _perplexity(
            model, tokenizer, texts, int(accuracy["max_length"]), device
        )
    finally:
        hooks.remove()

    comparison: Dict[str, float] = {}
    if baseline is not None:
        comparison = {
            "absolute_perplexity_delta": float(scheduled["perplexity"]) - float(baseline["perplexity"]),
            "relative_perplexity_delta": (
                float(scheduled["perplexity"]) / float(baseline["perplexity"]) - 1.0
                if float(baseline["perplexity"]) else float("inf")
            ),
        }

    return {
        "backend": "local_model_perplexity",
        "model_dir_name": model_dir.name,
        "device": str(device),
        "dtype": str(dtype).replace("torch.", ""),
        "seed": seed,
        "max_length": int(accuracy["max_length"]),
        "requested_samples": int(accuracy["max_samples"]),
        "model_load_elapsed_s": load_elapsed,
        "baseline": baseline,
        "scheduled_mxint8": scheduled,
        "comparison": comparison,
        "scheduler_stats": hooks.stats(),
        "modeling_status": {
            "activation_quantization": (
                "blockwise E8M0+INT8 with MX-controller admission; admitted blocks "
                "always use the fixed two-cycle 4-bit-digit path"
            ),
            "weight_quantization": (
                (
                    "ideal per-block full-swing INT8 with exact inverse scale"
                    if hooks.weight_encoding == "full_swing_exact"
                    else "blockwise E8M0+INT8"
                )
                if hooks.quantize_weights or hooks.adc_numeric_model == "per_digit_fixed6"
                else "disabled"
            ),
            "weight_encoding": hooks.weight_encoding,
            "admission": (
                (
                    "per-output-channel combined activation/weight exponents; "
                    f"each controller group spans {hooks.policy.group_size_blocks} input blocks"
                    if hooks.reduction == "none"
                    else "output-collapsed exponent approximation using weight profile"
                )
                if hooks.policy_mode == "importance_rules"
                else "single configured admission state with fixed p=8,r=4 execution"
            ),
            "fixed_adc_error": (
                "per-digit fixed 6-bit quantization"
                + (" plus existing probabilistic nonideality" if hooks.inject_adc else "")
                if hooks.adc_numeric_model == "per_digit_fixed6"
                else (
                    "existing output-level probabilistic approximation"
                    if hooks.inject_adc else "not injected; numeric-format error only"
                )
            ),
            "adc_numeric_model": hooks.adc_numeric_model,
            "dac_input_mapping": config["fixed_adc_model"]["input_mapping"],
            "adc_full_scale_fraction": config["fixed_adc_model"]["full_scale_fraction"],
            "adc_transfer_model": config["fixed_adc_model"]["transfer_model"],
            "paper_sndr_db": config["fixed_adc_model"]["paper_sndr_db"],
            "adaptive_adc": False,
        },
    }
