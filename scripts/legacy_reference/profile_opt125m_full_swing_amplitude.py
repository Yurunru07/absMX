"""Profile OPT-125M FFN weight swing before and after ideal full-swing mapping."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

import torch

from absmx_simulator.config import load_config
from absmx_simulator.numeric import (
    full_swing_integer_quantize,
    mxint8_integer_quantize,
)


INT8_MAX = 127.0
INT8_SPAN = 254.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default="absmx_simulator/configs/opt125m_dynamic_e2e.yaml",
    )
    parser.add_argument(
        "--output",
        default=(
            "absmx_simulator/results/opt125m_full_swing_amplitude/"
            "full_swing_amplitude.json"
        ),
    )
    return parser.parse_args()


def empty_totals() -> Dict[str, float]:
    return {
        "elements": 0.0,
        "blocks": 0.0,
        "nonzero_blocks": 0.0,
        "abs_sum": 0.0,
        "square_sum": 0.0,
        "block_peak_sum": 0.0,
        "block_span_sum": 0.0,
    }


def update(totals: Dict[str, float], q: torch.Tensor) -> None:
    qf = q.float()
    peak = qf.abs().amax(dim=-1)
    span = qf.amax(dim=-1) - qf.amin(dim=-1)
    nonzero = peak > 0
    totals["elements"] += float(qf.numel())
    totals["blocks"] += float(peak.numel())
    totals["nonzero_blocks"] += float(nonzero.sum().item())
    totals["abs_sum"] += float(qf.abs().sum().item())
    totals["square_sum"] += float(qf.square().sum().item())
    totals["block_peak_sum"] += float(peak[nonzero].sum().item())
    totals["block_span_sum"] += float(span[nonzero].sum().item())


def summarize(totals: Dict[str, float]) -> Dict[str, float]:
    elements = totals["elements"]
    blocks = totals["blocks"]
    nonzero = totals["nonzero_blocks"]
    mean_abs_code = totals["abs_sum"] / elements if elements else 0.0
    rms_code = (totals["square_sum"] / elements) ** 0.5 if elements else 0.0
    mean_peak = totals["block_peak_sum"] / nonzero if nonzero else 0.0
    mean_span = totals["block_span_sum"] / nonzero if nonzero else 0.0
    return {
        "elements": int(elements),
        "blocks": int(blocks),
        "nonzero_blocks": int(nonzero),
        "nonzero_block_fraction": nonzero / blocks if blocks else 0.0,
        "mean_absolute_mantissa_code": mean_abs_code,
        "mean_absolute_swing_fraction": mean_abs_code / INT8_MAX,
        "rms_mantissa_code": rms_code,
        "rms_swing_fraction": rms_code / INT8_MAX,
        "mean_block_peak_code": mean_peak,
        "mean_block_peak_utilization": mean_peak / INT8_MAX,
        "mean_block_peak_to_peak_code": mean_span,
        "mean_block_peak_to_peak_utilization": mean_span / INT8_SPAN,
    }


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    model_dir = Path(config["accuracy"]["model_dir"])
    checkpoint = model_dir / "pytorch_model.bin"
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    block_size = int(config["hardware"]["mx_block_size"])

    standard = empty_totals()
    full_swing = empty_totals()
    layer_count = 0
    for name, tensor in state.items():
        lowered = name.lower()
        if not (lowered.endswith("fc1.weight") or lowered.endswith("fc2.weight")):
            continue
        layer_count += 1
        standard_q, _, _, _ = mxint8_integer_quantize(tensor, block_size)
        full_q, _, _, _ = full_swing_integer_quantize(tensor, block_size)
        update(standard, standard_q)
        update(full_swing, full_q)

    result: Dict[str, Any] = {
        "model": "OPT-125M local checkpoint",
        "scope": "all 12 FC1 and 12 FC2 weight matrices",
        "block_size": block_size,
        "selected_layers": layer_count,
        "swing_definition": {
            "mean_absolute": "mean(|INT8 mantissa|) / 127 over all FFN weight elements",
            "rms": "sqrt(mean(INT8 mantissa^2)) / 127 over all FFN weight elements",
            "block_peak": "mean(max(|INT8 mantissa|) / 127) over nonzero blocks",
            "block_peak_to_peak": "mean((max(q)-min(q)) / 254) over nonzero blocks",
        },
        "standard_mxint8": summarize(standard),
        "full_swing_exact": summarize(full_swing),
        "claim_boundary": (
            "The exact inverse scale is an algorithmic upper bound. A finite gain "
            "codebook can reduce these utilization figures and adds metadata/circuit cost."
        ),
    }
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"JSON: {output}")


if __name__ == "__main__":
    main()
