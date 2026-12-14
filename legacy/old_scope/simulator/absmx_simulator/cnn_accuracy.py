"""ResNet-18/Imagenette evaluation under the fixed per-digit ADC model."""

from __future__ import annotations

import math
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch

from .numeric import fixed_adc_conv2d, fixed_adc_linear, mxint8_integer_quantize


IMAGENETTE_SYNSET_TO_CATEGORY = {
    "n01440764": "tench",
    "n02102040": "English springer",
    "n02979186": "cassette player",
    "n03000684": "chain saw",
    "n03028079": "church",
    "n03394916": "French horn",
    "n03417042": "garbage truck",
    "n03425413": "gas pump",
    "n03445777": "golf ball",
    "n03888257": "parachute",
}

RAW_STAT_KEYS = (
    "adc_conversions",
    "adc_saturation_count",
    "adc_abs_code_sum",
    "adc_code_count",
    "partial_signal_sq_sum",
    "partial_error_sq_sum",
)


def _select_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return device


def _select_dtype(name: str) -> torch.dtype:
    mapping = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    if name not in mapping:
        raise ValueError("cnn.dtype must be float32, float16, or bfloat16")
    return mapping[name]


def _stratified_indices(dataset: Any, max_images: int) -> List[int]:
    buckets: Dict[int, List[int]] = {index: [] for index in range(len(dataset.classes))}
    for index, (_, target) in enumerate(dataset.samples):
        buckets[int(target)].append(index)
    selected: List[int] = []
    offset = 0
    while len(selected) < min(max_images, len(dataset)):
        progressed = False
        for class_index in sorted(buckets):
            if offset < len(buckets[class_index]) and len(selected) < max_images:
                selected.append(buckets[class_index][offset])
                progressed = True
        if not progressed:
            break
        offset += 1
    return selected


class CNNFixedADCHooks:
    """Replace ResNet Conv2d/Linear outputs with MXINT8 fixed-ADC results."""

    def __init__(
        self,
        config: Dict[str, Any],
        digit_bits: int,
        paper_sndr_db: float,
        label: str,
    ):
        self.config = config
        self.digit_bits = int(digit_bits)
        self.paper_sndr_db = float(paper_sndr_db)
        self.label = label
        self.handles: List[Any] = []
        self.totals: Counter[str] = Counter()
        self.layer_totals: Dict[str, Counter[str]] = {}
        self.layer_kinds: Dict[str, str] = {}

    def _merge(self, layer_name: str, layer_kind: str, stats: Dict[str, Any]) -> None:
        counter = self.layer_totals.setdefault(layer_name, Counter())
        self.layer_kinds[layer_name] = layer_kind
        for key in RAW_STAT_KEYS:
            value = float(stats[key])
            self.totals[key] += value
            counter[key] += value

    def _conv_hook(
        self,
        layer_name: str,
        weight_q: torch.Tensor,
        weight_scales: torch.Tensor,
    ):
        def hook(module: torch.nn.Conv2d, args: Tuple[Any, ...], output: torch.Tensor):
            result, stats = fixed_adc_conv2d(
                args[0],
                module.weight,
                module.bias,
                stride=module.stride,
                padding=module.padding,
                dilation=module.dilation,
                groups=module.groups,
                precision_bits=8,
                digit_bits=self.digit_bits,
                block_size=int(self.config["hardware"]["mx_block_size"]),
                adc_bits=int(self.config["hardware"]["fixed_adc_bits"]),
                input_mapping=str(self.config["fixed_adc_model"]["input_mapping"]),
                full_scale_fraction=float(
                    self.config["fixed_adc_model"]["full_scale_fraction"]
                ),
                transfer_model=str(self.config["fixed_adc_model"]["transfer_model"]),
                paper_sndr_db=self.paper_sndr_db,
                inject_nonideality=(
                    self.config["fixed_adc_model"]["nonideality_model"]
                    == "existing_probabilistic"
                ),
                max_partial_elements=int(self.config["cnn"]["max_partial_elements"]),
                weight_q=weight_q,
                weight_scales=weight_scales,
            )
            self._merge(layer_name, "conv2d", stats)
            return result.to(dtype=output.dtype)

        return hook

    def _linear_hook(
        self,
        layer_name: str,
        weight_q: torch.Tensor,
        weight_scales: torch.Tensor,
    ):
        def hook(module: torch.nn.Linear, args: Tuple[Any, ...], output: torch.Tensor):
            result, stats = fixed_adc_linear(
                args[0],
                None,
                module.bias,
                precision_bits=8,
                digit_bits=self.digit_bits,
                block_size=int(self.config["hardware"]["mx_block_size"]),
                adc_bits=int(self.config["hardware"]["fixed_adc_bits"]),
                input_mapping=str(self.config["fixed_adc_model"]["input_mapping"]),
                full_scale_fraction=float(
                    self.config["fixed_adc_model"]["full_scale_fraction"]
                ),
                transfer_model=str(self.config["fixed_adc_model"]["transfer_model"]),
                paper_sndr_db=self.paper_sndr_db,
                inject_nonideality=(
                    self.config["fixed_adc_model"]["nonideality_model"]
                    == "existing_probabilistic"
                ),
                weight_q=weight_q,
                weight_scales=weight_scales,
            )
            self._merge(layer_name, "linear", stats)
            return result.to(dtype=output.dtype)

        return hook

    def register(self, model: torch.nn.Module) -> None:
        with torch.no_grad():
            for name, module in model.named_modules():
                if isinstance(module, torch.nn.Conv2d):
                    if module.groups != 1:
                        raise NotImplementedError(
                            f"Grouped convolution is not supported yet: {name}"
                        )
                    flat_weight = module.weight.detach().reshape(module.out_channels, -1)
                    weight_q, _, weight_scales, _ = mxint8_integer_quantize(
                        flat_weight, int(self.config["hardware"]["mx_block_size"])
                    )
                    self.handles.append(
                        module.register_forward_hook(
                            self._conv_hook(name, weight_q, weight_scales)
                        )
                    )
                elif isinstance(module, torch.nn.Linear):
                    weight_q, _, weight_scales, _ = mxint8_integer_quantize(
                        module.weight.detach(), int(self.config["hardware"]["mx_block_size"])
                    )
                    self.handles.append(
                        module.register_forward_hook(
                            self._linear_hook(name, weight_q, weight_scales)
                        )
                    )

    def remove(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    @staticmethod
    def _derived(counter: Counter[str], adc_bits: int) -> Dict[str, float]:
        count = float(counter["adc_code_count"])
        code_max = float((1 << (adc_bits - 1)) - 1)
        error_sq = float(counter["partial_error_sq_sum"])
        signal_sq = float(counter["partial_signal_sq_sum"])
        return {
            **{key: float(counter[key]) for key in RAW_STAT_KEYS},
            "saturation_rate": (
                float(counter["adc_saturation_count"]) / count if count else 0.0
            ),
            "code_utilization": (
                float(counter["adc_abs_code_sum"]) / (count * code_max) if count else 0.0
            ),
            "partial_adc_sqnr_db": (
                10.0 * math.log10(max(signal_sq, 1e-30) / error_sq)
                if error_sq else float("inf")
            ),
        }

    def stats(self) -> Dict[str, Any]:
        adc_bits = int(self.config["hardware"]["fixed_adc_bits"])
        return {
            "label": self.label,
            "digit_bits": self.digit_bits,
            "digit_cycles": 8 // self.digit_bits,
            "paper_sndr_db": self.paper_sndr_db,
            "total": self._derived(self.totals, adc_bits),
            "layers": {
                name: {
                    "kind": self.layer_kinds[name],
                    **self._derived(counter, adc_bits),
                }
                for name, counter in self.layer_totals.items()
            },
        }


def _evaluate(
    model: torch.nn.Module,
    loader: Iterable[Any],
    target_map: torch.Tensor,
    device: torch.device,
) -> Dict[str, Any]:
    logits_list: List[torch.Tensor] = []
    targets_list: List[torch.Tensor] = []
    start = time.perf_counter()
    model.eval()
    with torch.inference_mode():
        for images, local_targets in loader:
            images = images.to(device=device, dtype=next(model.parameters()).dtype)
            targets = target_map[local_targets].to(device)
            logits = model(images)
            logits_list.append(logits.detach().float().cpu())
            targets_list.append(targets.detach().cpu())
    logits = torch.cat(logits_list, dim=0)
    targets = torch.cat(targets_list, dim=0)
    top5 = logits.topk(5, dim=1).indices
    top1 = top5[:, 0]
    return {
        "logits": logits,
        "targets": targets,
        "top1_predictions": top1,
        "top1_accuracy": float((top1 == targets).float().mean().item()),
        "top5_accuracy": float((top5 == targets.unsqueeze(1)).any(dim=1).float().mean().item()),
        "images": int(targets.numel()),
        "elapsed_s": time.perf_counter() - start,
    }


def run_cnn_fixed_path(config: Dict[str, Any]) -> Dict[str, Any]:
    """Run ResNet-18 on the single fixed two-cycle 4-bit-digit path."""

    from torch.utils.data import DataLoader, Subset
    from torchvision import datasets, models

    cnn = config["cnn"]
    weights_path = Path(str(cnn["weights_path"]))
    data_dir = Path(str(cnn["data_dir"]))
    if not weights_path.exists():
        raise FileNotFoundError(f"CNN weights not found: {weights_path}")
    if not data_dir.exists():
        raise FileNotFoundError(f"CNN dataset not found: {data_dir}")

    seed = int(cnn["seed"])
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = _select_device(str(cnn["device"]))
    dtype = _select_dtype(str(cnn["dtype"]))

    weights_meta = models.ResNet18_Weights.DEFAULT
    categories = list(weights_meta.meta["categories"])
    dataset = datasets.ImageFolder(str(data_dir), transform=weights_meta.transforms())
    indices = _stratified_indices(dataset, int(cnn["max_images"]))
    subset = Subset(dataset, indices)
    loader = DataLoader(
        subset,
        batch_size=int(cnn["batch_size"]),
        shuffle=False,
        num_workers=int(cnn["num_workers"]),
        pin_memory=device.type == "cuda",
    )
    local_to_imagenet = torch.empty(len(dataset.classes), dtype=torch.long)
    for synset, local_index in dataset.class_to_idx.items():
        category = IMAGENETTE_SYNSET_TO_CATEGORY[synset]
        local_to_imagenet[local_index] = categories.index(category)
    class_counts = Counter(dataset.samples[index][1] for index in indices)

    model = models.resnet18(weights=None)
    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.to(device=device, dtype=dtype).eval()

    baseline = _evaluate(model, loader, local_to_imagenet, device)
    baseline_logits = baseline.pop("logits")
    baseline_predictions = baseline.pop("top1_predictions")
    # Per-image targets are tensors used only while computing the aggregate
    # metrics.  Keeping them in the report makes the otherwise scalar result
    # impossible to serialize with the standard JSON encoder.
    baseline.pop("targets")

    variants: List[Tuple[str, int, float]] = []
    if bool(cnn["include_format_only"]):
        variants.append(("ideal_mxint8_format_only", 4, 300.0))
    paper_sndr = float(config["fixed_adc_model"]["paper_sndr_db"])
    variants.append(("fixed_original_mxint8", 4, paper_sndr))

    records = []
    cases: Dict[str, Any] = {}
    for label, radix, snr in variants:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        hooks = CNNFixedADCHooks(config, radix, snr, label)
        hooks.register(model)
        try:
            result = _evaluate(model, loader, local_to_imagenet, device)
        finally:
            hooks.remove()
        logits = result.pop("logits")
        predictions = result.pop("top1_predictions")
        result.pop("targets")
        comparison = {
            "top1_drop_points": baseline["top1_accuracy"] - result["top1_accuracy"],
            "top5_drop_points": baseline["top5_accuracy"] - result["top5_accuracy"],
            "top1_prediction_agreement": float(
                (predictions == baseline_predictions).float().mean().item()
            ),
            "mean_logit_cosine": float(
                torch.nn.functional.cosine_similarity(
                    logits, baseline_logits, dim=1
                ).mean().item()
            ),
            "logit_mse": float(torch.mean((logits - baseline_logits).square()).item()),
        }
        adc_stats = hooks.stats()
        case = {
            "metrics": result,
            "comparison_to_fp32": comparison,
            "adc_stats": adc_stats,
        }
        cases[label] = case
        records.append(
            {
                "variant": label,
                "digit_bits": radix,
                "digit_cycles": 8 // radix,
                "top1_accuracy": result["top1_accuracy"],
                "top5_accuracy": result["top5_accuracy"],
                **comparison,
                "adc_conversions": adc_stats["total"]["adc_conversions"],
                "partial_adc_sqnr_db": adc_stats["total"]["partial_adc_sqnr_db"],
                "elapsed_s": result["elapsed_s"],
            }
        )

    return {
        "backend": "cnn_fixed_adc_two_cycle_4bit_path",
        "model": "torchvision_resnet18_imagenet1k",
        "dataset": "Imagenette-160 validation",
        "sample_selection": "deterministic class-balanced prefix",
        "images": len(indices),
        "class_counts": {
            dataset.classes[index]: int(count) for index, count in sorted(class_counts.items())
        },
        "device": str(device),
        "dtype": str(dtype).replace("torch.", ""),
        "seed": seed,
        "baseline": baseline,
        "records": records,
        "cases": cases,
        "modeling_status": {
            "convolution": "im2col patch GEMM with blockwise MXINT8 and per-digit fixed-ADC noise",
            "adc": config["fixed_adc_model"]["transfer_model"],
            "paper_sndr_db": config["fixed_adc_model"]["paper_sndr_db"],
            "stochastic_bitstream": "not explicitly modeled",
            "scope": "all ResNet-18 Conv2d and final Linear layers; BatchNorm/ReLU/pooling remain digital",
            "evidence_level": "real pretrained model and labeled real images; small stratified sample",
        },
    }
