"""Teacher-forced prompt/continuation sweeps using the v3 EFDA kernel."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import tempfile
import time
from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from .accuracy import AccuracyHooks, _is_selected_linear
from .numeric import mode_maps_from_importance, mxint8_integer_quantize
from .cim_attention_numeric import AttentionMatmuls, projection_kind

DEFAULT_LENGTHS = ((1024, 128), (1024, 512), (128, 512), (128, 1024))
DEFAULT_EPSILONS = (0.0, *(2.0 ** -i for i in range(8, 3, -1)))


@dataclass(frozen=True)
class SweepPoint:
    experiment: str
    epsilon: float
    stream_length: int


def points(epsilons, streams, anchor_epsilon, anchor_stream):
    cases = [SweepPoint("efda_only", value, 0) for value in dict.fromkeys((0.0, *epsilons))]
    if streams:
        cases.extend(SweepPoint("sc_only", 0.0, value) for value in (0, *streams))
        cases.extend(SweepPoint("combined", value, anchor_stream) for value in epsilons)
        cases.extend(
            SweepPoint("combined", anchor_epsilon, length) for length in streams
        )
    return list(dict.fromkeys(cases))


def token_windows(tokenizer, texts, width, samples):
    """Share non-overlapping starting offsets among all length pairs."""
    tokens = tokenizer("\n\n".join(texts), add_special_tokens=False, verbose=False)["input_ids"]
    available = len(tokens) // width
    if not available:
        raise ValueError(f"Need at least {width} corpus tokens; found {len(tokens)}")
    if samples > available:
        raise ValueError(f"Requested {samples} windows of {width} tokens; corpus has {available}")
    # Deterministically distribute starts over the corpus in full windows.
    offsets = [(index * available // samples) * width for index in range(samples)]
    return torch.tensor([tokens[start:start + width] for start in offsets]), offsets


class PhaseHooks(AccuracyHooks):
    """Temporarily replace selected FFN forwards using cached integer weights."""

    def __init__(self, config, prepared, seed):
        super().__init__(config)
        self.prepared = prepared
        self.phase = "prefill"
        self.seed = seed
        self.counts = defaultdict(Counter)
        self.max_budget = {}
        self.restores = []
        self.full_model = config["workload"]["scope"] == "model_matmuls"

    @contextmanager
    def installed(self):
        try:
            for name, module, weight_q, scales, exponents in self.prepared:
                had_override = "forward" in vars(module)
                self.restores.append((module, had_override, module.forward))
                module.forward = self._replacement(module, name, weight_q, scales, exponents)
            if self.full_model:
                for module in self.prepared.attention:
                    original = module.forward
                    self.restores.append((module, "forward" in vars(module), original))
                    module.forward = self._attention_forward(
                        original, getattr(module, "num_key_value_groups", 1)
                    )
            yield self
        finally:
            for module, had_override, original in reversed(self.restores):
                if had_override:
                    module.forward = original
                else:
                    del module.forward
            self.restores.clear()

    def _replacement(self, module, name, weight_q, scales, exponents):
        kind = projection_kind(name)
        width = module.in_features

        def forward(activation):
            rows = activation.reshape(-1, width)
            return self.matmul(kind, rows, weight_q, scales, exponents, module.bias).reshape(
                *activation.shape[:-1], module.out_features
            )

        return forward

    def _attention_forward(self, original, query_group):
        def forward(*args, **kwargs):
            with AttentionMatmuls(self, query_group) as mode:
                result = original(*args, **kwargs)
            if mode.calls != 2:
                raise RuntimeError(f"Expected QK and PV from eager attention, observed {mode.calls} matmuls")
            return result
        return forward

    def matmul(self, kind, rows, weight_q, scales, exponents, bias=None):
        chunk = int(self.config["accuracy"]["vector_chunk"])
        group = self.policy.group_size_blocks
        output = []
        # Bound the largest exponent/partial tensor, including vocabulary projections.
        blocks = exponents.shape[-1]
        columns = max(1, min(weight_q.shape[0], 1048576 // (chunk * blocks))) if self.full_model else weight_q.shape[0]
        for vectors in rows.split(chunk):
            activation_exp = None
            if self.policy.error_budget:
                _, activation_exp, _, _ = mxint8_integer_quantize(vectors, self.block_size)
            column_results = []
            for start in range(0, weight_q.shape[0], columns):
                end = start + columns
                profile = exponents[start:end]
                if self.policy.error_budget == 0.0:
                    precision, digits = 8, 4
                    self.counts[self.phase][kind, "total"] += (
                        vectors.shape[0] * profile.shape[0] * blocks
                    )
                else:
                    precision, digits, gaps = mode_maps_from_importance(
                        activation_exp, profile, self.policy
                    )
                    skipped = precision == 0
                    self.counts[self.phase][kind, "total"] += skipped.numel()
                    self.counts[self.phase][kind, "skipped"] += skipped.sum()
                    weights = torch.exp2(-gaps.float()).masked_fill_(~skipped, 0.0)
                    tail = weights.shape[-1] % group
                    groups = weights.shape[-1] // group
                    if groups:
                        max_weight = weights[..., :groups * group].unflatten(-1, (groups, group))
                        max_weight = max_weight.sum(-1).amax()
                    else:
                        max_weight = weights.new_zeros(())
                    if tail:
                        max_weight = torch.maximum(max_weight, weights[..., -tail:].sum(-1).amax())
                    previous = self.max_budget.get(self.phase)
                    self.max_budget[self.phase] = (
                        max_weight if previous is None else torch.maximum(previous, max_weight)
                    )
                    del gaps, weights, skipped
                result, _ = self._fixed_adc(
                    vectors, None if bias is None else bias[start:end], precision, digits,
                    weight_q[start:end], scales[start:end], dual_offset=self.full_model,
                    collect_adc_stats=False, operator=kind,
                    known_binary_admission=self.policy.admission_rule == "budget",
                )
                column_results.append(result)
            output.append(torch.cat(column_results, dim=-1))
        return torch.cat(output)

    def summary(self):
        summary = {}
        for phase, counts in self.counts.items():
            by_kind = {
                kind: {"blocks": int(counts[kind, "total"]), "rejected": int(counts[kind, "skipped"])}
                for kind, metric in counts if metric == "total"
            }
            blocks = sum(item["blocks"] for item in by_kind.values())
            rejected = sum(item["rejected"] for item in by_kind.values())
            max_u = float(self.max_budget.get(phase, 0.0))
            summary[phase] = {
                "blocks": blocks, "rejected": rejected, "skip_fraction": rejected / blocks,
                "max_budget_used": max_u, "budget_respected": max_u <= self.policy.error_budget + 1e-8,
                "by_kind": by_kind,
            }
        return summary


class PreparedWeights(list):
    def __init__(self):
        super().__init__()
        self.attention = []


def prepare_weights(model, block_size, full_model=False):
    prepared = PreparedWeights()
    for name, module in model.named_modules():
        if full_model and name.endswith(".self_attn"):
            prepared.attention.append(module)
        if (_is_selected_linear(name, module, "ffn") or
                (full_model and isinstance(module, torch.nn.Linear) and projection_kind(name))):
            q, exponents, scales, _ = mxint8_integer_quantize(module.weight.detach(), block_size)
            prepared.append((name, module, q.to(torch.int8), scales, exponents))
    if not prepared:
        raise ValueError("No OPT or SwiGLU FFN linear layers were found")
    if full_model and len(prepared.attention) != model.config.num_hidden_layers:
        raise ValueError("Did not find a self-attention module for every decoder layer")
    return prepared


def phase_perplexity(model, windows, prompt_tokens, output_tokens, hooks=None):
    """Score the first target with prefill and targets 2..D with cached GEMVs."""
    device = next(model.parameters()).device
    output_layer = model.get_output_embeddings()
    full_model = hooks.full_model if hooks else getattr(model.config, "_absmx_full_matmuls", False)
    losses = {phase: torch.zeros((), dtype=torch.float64, device=device)
              for phase in ("prefill", "prefill_prompt", "decode")}
    counts = Counter()
    start = time.perf_counter()
    for sample_index, row in enumerate(windows):
        ids = row.unsqueeze(0).to(device)
        if hooks is not None:
            torch.manual_seed(hooks.seed + sample_index)
            hooks.phase = "prefill"
        state = model.base_model(input_ids=ids[:, :prompt_tokens], use_cache=True)
        # Limit vocab-logit memory on long prompts and large vocabularies.
        hidden = state.last_hidden_state[0]
        logits = output_layer(hidden[-1:]).float()
        losses["prefill"] += F.cross_entropy(logits, ids[:, prompt_tokens], reduction="sum")
        counts["prefill"] += 1
        prompt_targets = 0 if full_model else prompt_tokens - 1
        for start_index in range(0, prompt_targets, 64):
            end_index = min(start_index + 64, prompt_tokens - 1)
            prompt_logits = output_layer(hidden[start_index:end_index]).float()
            losses["prefill_prompt"] += F.cross_entropy(
                prompt_logits, ids[0, start_index + 1:end_index + 1], reduction="sum"
            )
            counts["prefill_prompt"] += end_index - start_index
        cache = state.past_key_values
        if output_tokens > 1 and cache is None:
            raise RuntimeError("Model did not provide a KV cache")
        if hooks is not None:
            hooks.phase = "decode"
        for index in range(prompt_tokens, prompt_tokens + output_tokens - 1):
            state = model.base_model(
                input_ids=ids[:, index:index + 1], past_key_values=cache, use_cache=True
            )
            cache = state.past_key_values
            logits = output_layer(state.last_hidden_state[:, -1, :]).float()
            losses["decode"] += F.cross_entropy(logits, ids[:, index + 1], reduction="sum")
            counts["decode"] += 1
    result = {}
    for phase, count in counts.items():
        if count == 0:
            continue
        nll = float(losses[phase]) / count
        result[phase] = {"prediction_tokens": count, "mean_nll": nll, "perplexity": math.exp(nll)}
    total_nll = float(losses["prefill"] + losses["decode"])
    if not math.isfinite(total_nll):
        raise FloatingPointError("Non-finite continuation NLL")
    continuation_tokens = counts["prefill"] + counts["decode"]
    result["continuation"] = {
        "prediction_tokens": continuation_tokens,
        "mean_nll": total_nll / continuation_tokens,
        "perplexity": math.exp(total_nll / continuation_tokens),
    }
    result["elapsed_s"] = time.perf_counter() - start
    return result


def point_config(base: dict[str, Any], point: SweepPoint):
    config = copy.deepcopy(base)
    config["accuracy"].update(
        scope="ffn", weight_encoding="e8m0", adc_numeric_model="per_digit_fixed6",
        policy_mode="importance_rules", weight_importance_reduction="none",
        inject_fixed_adc_error=False,
    )
    config["policy"].update(admission_rule="budget", error_budget=point.epsilon, trace_csv=None)
    config["fixed_adc_model"].update(
        transfer_model="paper_sndr_surrogate" if point.experiment == "combined" else "ideal",
        nonideality_model="none", mbs_error_enabled=point.experiment == "combined",
        sc_stream_enabled=point.stream_length > 0,
    )
    if point.stream_length:
        config["fixed_adc_model"]["sc_stream_length"] = point.stream_length
    return config

def set_request_length(config, prompt_tokens, output_tokens):
    config["workload"].update(
        seq_len=prompt_tokens, context_len=prompt_tokens,
        generated_tokens=output_tokens - 1,
    )


def admission_overrides(schedule):
    overrides = {}
    for phase, row in schedule.items():
        for kind, counts in row["by_kind"].items():
            fraction = counts["rejected"] / counts["blocks"]
            if kind in {"fc1", "fc2"}:
                operation = "gemv" if phase == "decode" else "gemm"
                name = f"{phase}_ffn_{kind}_{operation}"
            else:
                name = f"{phase}_{kind}"
            overrides[name] = [
                {"precision_bits": 8, "digit_bits": 4, "fraction": 1.0 - fraction},
                {"precision_bits": 0, "digit_bits": 4, "fraction": fraction},
            ]
    return overrides


def _analytic_for_point(config, schedule, prompt_tokens, output_tokens, stream_length,
                        *, efda_enabled=True):
    from .hardware import run_analytic

    case = copy.deepcopy(config)
    set_request_length(case, prompt_tokens, output_tokens)
    scope = case["workload"]["scope"]
    case["workload"].update(scope=scope, mode="both", batch_size=1)
    overrides = admission_overrides(schedule) if efda_enabled else {}
    case["policy"].update(trace_csv=None, overrides=overrides)
    if not efda_enabled:
        case["energy"]["mx_controller_fj_per_chip_wave"] = 0.0
    # Zero denotes disabling numerical error while retaining the length-7 hardware.
    hardware_length = stream_length or 7
    delta_clocks = hardware_length - 7
    energy_profile = case["sc_energy_by_stream_length"].get(hardware_length)
    if delta_clocks:
        # One added SC sample occupies one ADC clock per input digit.
        clocks = case["datapath"]["macro_clocks_per_digit"]
        if clocks is None:
            hw = case["hardware"]
            clocks = sum(hw[key] for key in
                         ("fixed_adc_conversion_clocks", "pre_mac_clocks", "charge_mac_clocks"))
        case["datapath"]["macro_clocks_per_digit"] = clocks + delta_clocks
        case["hardware"]["fixed_adc_conversion_clocks"] += delta_clocks
        case["latency"]["legacy_clocks_per_tile"] += 2 * delta_clocks
        case["calibration"]["enabled"] = False
        if energy_profile:
            case["energy"].update({key: value for key, value in energy_profile.items()
                                   if key != "provenance"})
    summary = run_analytic(case)["summary"]
    energy_modeled = not delta_clocks or energy_profile is not None
    metadata = {
        "hardware_sc_stream_length": hardware_length,
        "adc_conversion_clocks": case["hardware"]["fixed_adc_conversion_clocks"],
        "sc_energy_source": (
            energy_profile["provenance"] if energy_profile else
            ("configured length-7 hardware parameters" if energy_modeled else None)
        ),
    }
    if not energy_modeled:
        # The underlying mapper also calculates energy with its reference
        # constants. Return timing and operation counts only for this case.
        return {
            **metadata,
            "scope": summary["scope"],
            "estimated_latency_s": summary["estimated_latency_s"],
            "phase_summaries": [
                {key: row[key] for key in ("phase", "useful_ops", "latency_s", "ffn_latency_s",
                                           "chip_sram_bits", "tile_reg_bits", "external_transfer_bits")}
                for row in summary["phase_summaries"]
            ],
        }
    return {**summary, **metadata}


def _check_geometry(actual, config):
    from .workloads import model_geometry

    shape = model_geometry(config)
    family = actual.model_type
    if family not in {"opt", "qwen3"}:
        raise ValueError(f"Supported model families are OPT and dense Qwen3, found {family}")
    ffn = actual.ffn_dim if family == "opt" else actual.intermediate_size
    head_dim = getattr(actual, "head_dim", None) or actual.hidden_size // actual.num_attention_heads
    kv_heads = getattr(actual, "num_key_value_heads", None) or actual.num_attention_heads
    expected = (actual.hidden_size, ffn, actual.num_hidden_layers,
                actual.num_attention_heads, kv_heads, head_dim, family == "qwen3")
    modeled = (shape.hidden_size, shape.ffn_dim, shape.num_layers, shape.num_heads,
               shape.num_kv_heads, shape.head_dim, shape.gated_ffn)
    if expected != modeled:
        raise ValueError(f"Checkpoint and --model geometry disagree: {expected} vs {modeled}")
    if getattr(actual, "use_sliding_window", False):
        raise ValueError("Sensitivity accounting requires full causal attention")
    if config["workload"]["scope"] == "model_matmuls":
        embedding = getattr(actual, "word_embed_proj_dim", None) or actual.hidden_size
        if embedding != (shape.embedding_dim or shape.hidden_size) or actual.vocab_size != shape.vocab_size:
            raise ValueError("Checkpoint vocabulary or embedding projection disagrees with workload")


def _weight_files(model_dir):
    for filename in ("model.safetensors", "model.safetensors.index.json",
                     "pytorch_model.bin", "pytorch_model.bin.index.json"):
        path = model_dir / filename
        if not path.is_file():
            continue
        if not filename.endswith(".index.json"):
            return [path]
        index = json.loads(path.read_text(encoding="utf-8"))
        shards = [model_dir / name for name in sorted(set(index["weight_map"].values()))]
        if not shards or any(not shard.is_file() or shard.stat().st_size == 0 for shard in shards):
            raise ValueError(f"Missing or empty checkpoint shards listed in {path}")
        return [path, *shards]
    raise FileNotFoundError(f"No PyTorch or safetensors checkpoint found in {model_dir}")


def _write_checkpoint(path, payload):
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, delete=False
        ) as handle:
            temporary = Path(handle.name)
            json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _case_key(point):
    return point.epsilon, point.stream_length, point.experiment == "combined"


def run_sensitivity(config, args, out):
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, __version__

    from .accuracy import _load_texts, _select_device, _select_dtype
    from .reporting import write_records_csv

    if config["datapath"]["preset"] != "absmx" or not config["datapath"]["enable_admission"]:
        raise ValueError("Sensitivity evaluation requires the admission-enabled absMX datapath")
    accuracy = config["accuracy"]
    full_model = config["workload"]["scope"] == "model_matmuls"
    if not accuracy["model_dir"] or not accuracy["text_file"]:
        raise ValueError("Provide --model-dir and --text-file or their accuracy YAML fields")
    cases = points(args.epsilons, args.streams, 2.0 ** -6, 7)
    if getattr(args, "primary_only", False):
        cases = [SweepPoint("efda_only", 0., 0), *(point for point in cases if point.experiment == "combined")]
    elif full_model and args.streams:
        cases.insert(1, SweepPoint("combined", 0., 0))
    lengths = tuple(dict.fromkeys(args.lengths or DEFAULT_LENGTHS))
    samples = int(accuracy["max_samples"])
    if samples < 1:
        raise ValueError("At least one sample is required")
    width = max(prompt + output for prompt, output in lengths)
    device = _select_device(accuracy["device"])
    dtype = _select_dtype(accuracy["dtype"], device)
    model_dir = Path(accuracy["model_dir"]).resolve()
    files = _weight_files(model_dir)
    if files[0].stat().st_size == 0:
        raise ValueError(f"Empty checkpoint: {files[0]}")
    model_config = AutoConfig.from_pretrained(model_dir, local_files_only=True)
    _check_geometry(model_config, config)
    max_positions = getattr(model_config, "max_position_embeddings", None)
    if max_positions is not None and width - 1 > max_positions:
        raise ValueError(f"{width - 1} processed tokens exceed model context {max_positions}")
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    windows, offsets = token_windows(
        tokenizer, _load_texts(accuracy["text_file"], None), width, samples
    )
    gpu = None
    if device.type == "cuda":
        if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
            raise ValueError("Configured CUDA device lacks bfloat16 support")
        info = torch.cuda.get_device_properties(device)
        gpu = {"name": info.name, "total_bytes": info.total_memory, "cuda": torch.version.cuda}
    print(
        f"{config['workload']['model']}: {len(lengths)} length pairs, {samples} samples, "
        f"{len({_case_key(point) for point in cases})} distinct numeric cases per pair, "
        f"{sum(output - 1 for _, output in lengths) * samples} decode steps per sweep point; "
        f"device={device}, dtype={dtype}, GPU={gpu}",
        flush=True,
    )
    if args.preflight:
        return

    records = []
    metadata = {
        "model": config["workload"]["model"], "model_dir": str(model_dir),
        "text_file": accuracy["text_file"], "token_offsets": offsets,
        "seed": accuracy["seed"], "device": str(device), "dtype": str(dtype),
        "samples": samples, "epsilons": args.epsilons, "stream_lengths": args.streams,
        "length_pairs": lengths,
        "mx_block_size": config["hardware"]["mx_block_size"],
        "group_size_blocks": config["policy"]["group_size_blocks"],
        "attention_query_tile": config["workload"]["attention_query_tile"],
        "primary_only": getattr(args, "primary_only", False),
        "vector_chunk": accuracy["vector_chunk"],
        "protocol": "teacher-forced continuation with KV cache and first token counted in prefill",
        "hardware_reference": "length-dependent SC timing and energy with explicit per-length calibration",
        "performance_scope": config["workload"]["scope"],
        "accuracy_scope": "all model matmuls" if full_model else "FFN error injection",
        "attention_hardware_errors": config["fixed_adc_model"]["attention_hardware_errors"],
        "adc_sndr_reference": "effective ADC window / sqrt(2), excluding DC offset" if full_model else "partial RMS",
        "run_floating_point_reference": bool(accuracy["run_baseline"]),
        "gpu": gpu, "torch": str(torch.__version__), "transformers": __version__,
        "tokens_sha256": hashlib.sha256(windows.numpy().tobytes()).hexdigest(),
        "model_config_sha256": hashlib.sha256((model_dir / "config.json").read_bytes()).hexdigest(),
        "weight_files": [(path.name, path.stat().st_size, path.stat().st_mtime_ns) for path in files],
        "configuration_sha256": hashlib.sha256(
            json.dumps(config, sort_keys=True).encode()
        ).hexdigest(),
        "source_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in [*sorted(Path(__file__).parent.glob("*.py")),
                         Path(__file__).parents[1] / "absmx_power_model.py"]
        },
    }
    metadata = json.loads(json.dumps(metadata))
    protocol = out / "protocol.json"
    if protocol.exists():
        if not args.resume:
            raise ValueError(f"{protocol} already exists; use --resume or another --output-dir")
        prior = json.loads(protocol.read_text(encoding="utf-8"))
        if prior != metadata:
            differ = sorted(key for key in prior.keys() | metadata.keys() if prior.get(key) != metadata.get(key))
            raise ValueError(f"Resume protocol differs in {differ}; use another --output-dir")
    else:
        _write_checkpoint(protocol, metadata)
    model = None

    def load_model():
        nonlocal model
        if model is None:
            model = AutoModelForCausalLM.from_pretrained(
                model_dir, torch_dtype=dtype, local_files_only=True,
                **({"attn_implementation": "eager"} if full_model else {}),
            ).to(device).eval()
            model.config._absmx_full_matmuls = full_model
        return model

    with torch.inference_mode():
        weights = None
        for prompt, output in lengths:
            fp = {}
            if accuracy["run_baseline"]:
                baseline_path = out / f"{prompt}_{output}_fp.json"
                if baseline_path.is_file():
                    fp = json.loads(baseline_path.read_text(encoding="utf-8"))
                else:
                    fp = phase_perplexity(load_model(), windows, prompt, output)
                    _write_checkpoint(baseline_path, fp)
            cache = {}
            for point in cases:
                key = _case_key(point)
                stem = f"{prompt}_{output}_{point.experiment}_eps{point.epsilon!r}_sc{point.stream_length}"
                case_path = out / f"{stem}.json"
                existing_case = case_path.is_file()
                if existing_case:
                    prior = json.loads(case_path.read_text(encoding="utf-8"))
                    cache[key] = prior["scheduled_mxint8"], prior["scheduler"], prior["analytic"]
                if key not in cache:
                    model = load_model()
                    if device.type == "cuda":
                        torch.cuda.reset_peak_memory_stats(device)
                    if weights is None:
                        weights = prepare_weights(model, config["hardware"]["mx_block_size"], full_model)
                    hooks = PhaseHooks(point_config(config, point), weights, int(accuracy["seed"]))
                    with hooks.installed():
                        quality = phase_perplexity(model, windows, prompt, output, hooks)
                    if device.type == "cuda":
                        quality["cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
                        quality["cuda_peak_reserved_bytes"] = torch.cuda.max_memory_reserved(device)
                    schedule = hooks.summary()
                    if not all(row["budget_respected"] for row in schedule.values()):
                        raise RuntimeError("Observed a rejection group exceeding its EFDA budget")
                    analytic = _analytic_for_point(
                        config, schedule, prompt, output, point.stream_length,
                        efda_enabled=point.epsilon > 0 if full_model else True,
                    )
                    cache[key] = quality, schedule, analytic
                quality, schedule, analytic = cache[key]
                _write_checkpoint(case_path, {
                    **metadata, "prompt_tokens": prompt, "output_tokens": output,
                    "experiment": point.experiment, "epsilon": point.epsilon,
                    "sc_stream_length": point.stream_length,
                    "numeric_model": point_config(config, point)["fixed_adc_model"],
                    "floating_point": fp, "scheduled_mxint8": quality,
                    "scheduler": schedule, "analytic": analytic,
                })
                core = {row["phase"]: row for row in analytic["phase_summaries"]} if analytic else {}
                hosts = analytic.get("host_attention", {}).get("phases", {}) if analytic else {}
                quality_scopes = ("continuation",) if full_model else ("prefill_prompt", "prefill", "decode", "continuation")
                for phase in quality_scopes:
                    if phase not in quality:
                        continue
                    metric = quality[phase]
                    ideal = cache[0.0, 0, False][0][phase]
                    record = {
                        "model": config["workload"]["model"], "samples": samples,
                        "prompt_tokens": prompt, "output_tokens": output, "phase": phase,
                        "experiment": point.experiment, "epsilon": point.epsilon,
                        "sc_stream_length": point.stream_length,
                        "prediction_tokens": metric["prediction_tokens"],
                        "ppl": metric["perplexity"], "mean_nll": metric["mean_nll"],
                        "fp_ppl": fp.get(phase, {}).get("perplexity"),
                        "ideal_mxint8_ppl": ideal["perplexity"],
                        "delta_mean_nll_vs_ideal": metric["mean_nll"] - ideal["mean_nll"],
                        "relative_ppl_delta_vs_ideal": metric["perplexity"] / ideal["perplexity"] - 1.0,
                        "simulator_elapsed_s": quality["elapsed_s"] if phase == "continuation" else None,
                        "cuda_peak_allocated_bytes": quality.get("cuda_peak_allocated_bytes"),
                        "cuda_peak_reserved_bytes": quality.get("cuda_peak_reserved_bytes"),
                        "skip_fraction": schedule.get(phase, {}).get("skip_fraction"),
                        "max_budget_used": schedule.get(phase, {}).get("max_budget_used"),
                        "hardware_sc_stream_length": analytic["hardware_sc_stream_length"],
                        "adc_conversion_clocks": analytic["adc_conversion_clocks"],
                        "sc_energy_source": analytic["sc_energy_source"],
                        "ffn_energy_j": (
                            sum(row["ffn_energy_j"] for row in core.values())
                            if phase == "continuation" and analytic["sc_energy_source"]
                            else core.get(phase, {}).get("ffn_energy_j")
                        ),
                        "ffn_latency_s": (
                            sum(row["ffn_latency_s"] for row in core.values())
                            if analytic and phase == "continuation" else core.get(phase, {}).get("ffn_latency_s")
                        ),
                        "cim_energy_j": (
                            analytic.get("total_energy_j") if phase == "continuation"
                            else core.get(phase, {}).get("total_energy_j")
                        ),
                        "cim_latency_s": (
                            analytic["estimated_latency_s"] if phase == "continuation"
                            else core.get(phase, {}).get("latency_s")
                        ),
                        "cim_tops_per_w": (
                            analytic.get("effective_tops_per_w") if phase == "continuation"
                            else core.get(phase, {}).get("effective_tops_per_w")
                        ),
                    }
                    if config["host_attention"]["enabled"]:
                        combined = hosts.get(phase, {})
                        if analytic and phase == "continuation":
                            combined = analytic.get("host_attention", {})
                        record["ffn_plus_attention_energy_j"] = combined.get("ffn_plus_attention_energy_j")
                        record["ffn_plus_attention_latency_s"] = combined.get("ffn_plus_attention_latency_s")
                    records.append(record)
                write_records_csv(out / "sensitivity_summary.csv", records)
                status = "resumed" if existing_case else "done"
                print(f"[{status}] {stem}: continuation PPL={quality['continuation']['perplexity']:.6g}", flush=True)
