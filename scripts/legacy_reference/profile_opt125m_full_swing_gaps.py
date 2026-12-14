"""Profile full-swing effective exponent gaps for sparse 1/2/4-bit scheduling."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

from absmx_simulator.accuracy import _load_texts, _select_device, _select_dtype
from absmx_simulator.config import load_config
from absmx_simulator.numeric import mxint8_integer_quantize, weight_exponent_profile


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default="absmx_simulator/configs/opt125m_dynamic_e2e.yaml",
    )
    parser.add_argument("--max-samples", type=int, default=1)
    parser.add_argument("--max-length", type=int, default=32)
    parser.add_argument("--target-r1", type=float, default=0.05)
    parser.add_argument("--target-r2-cumulative", type=float, default=0.20)
    parser.add_argument("--hist-max", type=float, default=16.0)
    parser.add_argument("--hist-step", type=float, default=0.01)
    parser.add_argument(
        "--output",
        default="absmx_simulator/results/opt125m_full_swing_sparse124/gap_profile.json",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    accuracy = config["accuracy"]
    device = _select_device(str(accuracy["device"]))
    dtype = _select_dtype(str(accuracy["dtype"]), device)
    block_size = int(config["hardware"]["mx_block_size"])
    group_blocks = int(config["policy"]["group_size_blocks"])

    local_cache = Path(__file__).resolve().parent / "absmx_simulator" / ".hf_cache"
    os.environ.setdefault("HF_HOME", str(local_cache))
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_dir = Path(accuracy["model_dir"])
    texts = _load_texts(accuracy["text_file"], int(args.max_samples))
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir), local_files_only=True, torch_dtype=dtype
    ).to(device).eval()

    bins = int(round(float(args.hist_max) / float(args.hist_step)))
    hist = torch.zeros(bins, dtype=torch.float64)
    overflow = 0
    total = 0
    layer_counts: Dict[str, int] = {}
    handles: List[Any] = []

    def make_hook(layer_name: str, profile_cpu: torch.Tensor):
        profile = profile_cpu.to(device=device, dtype=torch.float32)

        def hook(module: torch.nn.Module, inputs: tuple[Any, ...]):
            nonlocal overflow, total, hist
            if not inputs or not torch.is_tensor(inputs[0]):
                return None
            activation = inputs[0]
            _, activation_exp, _, _ = mxint8_integer_quantize(activation, block_size)
            activation_exp = activation_exp.float()
            layer_total = 0
            # Chunk output channels so profiling does not materialize the full
            # token x output x block map for large FC1 layers at once.
            for output_start in range(0, profile.shape[0], 256):
                weight_chunk = profile[output_start : output_start + 256]
                combined = activation_exp.unsqueeze(-2) + weight_chunk.reshape(
                    *([1] * (activation_exp.dim() - 1)), *weight_chunk.shape
                )
                blocks = combined.shape[-1]
                for block_start in range(0, blocks, group_blocks):
                    segment = combined[..., block_start : block_start + group_blocks]
                    gaps = segment.amax(dim=-1, keepdim=True) - segment
                    values = gaps.reshape(-1)
                    in_range = values < float(args.hist_max)
                    if in_range.any():
                        hist += torch.histc(
                            values[in_range],
                            bins=bins,
                            min=0.0,
                            max=float(args.hist_max),
                        ).double().cpu()
                    overflow += int((~in_range).sum().item())
                    count = int(values.numel())
                    total += count
                    layer_total += count
            layer_counts[layer_name] = layer_counts.get(layer_name, 0) + layer_total
            return None

        return hook

    with torch.no_grad():
        for name, module in model.named_modules():
            if not isinstance(module, torch.nn.Linear):
                continue
            if not (name.lower().endswith("fc1") or name.lower().endswith("fc2")):
                continue
            profile = weight_exponent_profile(
                module.weight.detach(), block_size, "none", "full_swing_exact"
            ).cpu()
            handles.append(module.register_forward_pre_hook(make_hook(name, profile)))

        for text in texts:
            encoded = tokenizer(
                text,
                return_tensors="pt",
                max_length=int(args.max_length),
                truncation=True,
                padding=False,
            )
            encoded = {key: value.to(device) for key, value in encoded.items()}
            model(**encoded, use_cache=False)

    for handle in handles:
        handle.remove()

    counts = hist.numpy()
    cdf = np.cumsum(counts) / max(total, 1)

    def threshold_for_fraction(target: float) -> float:
        index = int(np.searchsorted(cdf, target, side="left"))
        index = min(max(index, 0), bins - 1)
        return float((index + 1) * float(args.hist_step))

    r1_threshold = threshold_for_fraction(float(args.target_r1))
    r2_threshold = threshold_for_fraction(float(args.target_r2_cumulative))
    r1_fraction = float(cdf[min(int(round(r1_threshold / args.hist_step)) - 1, bins - 1)])
    r12_fraction = float(cdf[min(int(round(r2_threshold / args.hist_step)) - 1, bins - 1)])
    result = {
        "model": "OPT-125M local checkpoint",
        "samples": len(texts),
        "max_length": int(args.max_length),
        "device": str(device),
        "dtype": str(dtype).replace("torch.", ""),
        "definition": (
            "gap = max_group(activation E8M0 exponent + log2(full-swing weight inverse scale)) "
            "minus the block value, per output channel and up-to-32-block group"
        ),
        "targets": {
            "r1_fraction": float(args.target_r1),
            "r1_plus_r2_fraction": float(args.target_r2_cumulative),
        },
        "recommended_thresholds": {
            "r1_if_gap_lt": r1_threshold,
            "r2_if_gap_lt": r2_threshold,
            "r4_otherwise": True,
        },
        "histogram_estimated_fractions": {
            "r1": r1_fraction,
            "r2": r12_fraction - r1_fraction,
            "r4": 1.0 - r12_fraction,
        },
        "total_output_blocks": total,
        "overflow_count": overflow,
        "overflow_fraction": overflow / total if total else 0.0,
        "histogram": {
            "start": 0.0,
            "step": float(args.hist_step),
            "end": float(args.hist_max),
            "counts": counts.astype(np.int64).tolist(),
        },
        "layer_counts": layer_counts,
    }
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "histogram"}, indent=2))
    print(f"JSON: {output}")


if __name__ == "__main__":
    main()
