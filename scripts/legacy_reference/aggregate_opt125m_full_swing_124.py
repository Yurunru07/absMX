"""Aggregate paired multi-seed OPT-125M full-swing/1-2-4 experiments."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path
from typing import Any, Dict

import torch

from absmx_simulator.config import load_config
from absmx_simulator.numeric import full_swing_fake_quantize, mxint8_fake_quantize


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", help="Per-seed full_swing_124_ppl.json files")
    parser.add_argument(
        "--config",
        default="absmx_simulator/configs/opt125m_dynamic_e2e.yaml",
    )
    parser.add_argument("--format-only-json", default=None)
    parser.add_argument(
        "--output-dir",
        default="absmx_simulator/results/opt125m_full_swing_124_aggregate",
    )
    return parser.parse_args()


def mean_sd(values: list[float]) -> Dict[str, float]:
    return {
        "mean": float(statistics.mean(values)),
        "sample_std": float(statistics.stdev(values)) if len(values) > 1 else 0.0,
        "min": float(min(values)),
        "max": float(max(values)),
    }


def weight_error_statistics(config_path: str) -> Dict[str, float | int]:
    config = load_config(config_path)
    checkpoint = Path(config["accuracy"]["model_dir"]) / "pytorch_model.bin"
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    signal_sq = standard_error_sq = full_swing_error_sq = 0.0
    elements = 0
    standard_max_error = full_swing_max_error = 0.0
    matrices = 0
    for name, tensor in state.items():
        if not (name.endswith(".fc1.weight") or name.endswith(".fc2.weight")):
            continue
        weight = tensor.float()
        standard, _ = mxint8_fake_quantize(weight, 8, 32)
        full_swing, _ = full_swing_fake_quantize(weight, 8, 32)
        signal_sq += float(weight.square().sum())
        standard_error_sq += float((standard - weight).square().sum())
        full_swing_error_sq += float((full_swing - weight).square().sum())
        standard_max_error = max(standard_max_error, float((standard - weight).abs().max()))
        full_swing_max_error = max(full_swing_max_error, float((full_swing - weight).abs().max()))
        elements += int(weight.numel())
        matrices += 1
    return {
        "matrices": matrices,
        "elements": elements,
        "standard_mse": standard_error_sq / elements,
        "full_swing_mse": full_swing_error_sq / elements,
        "mse_reduction_fraction": 1.0 - full_swing_error_sq / standard_error_sq,
        "standard_sqnr_db": 10.0 * math.log10(signal_sq / standard_error_sq),
        "full_swing_sqnr_db": 10.0 * math.log10(signal_sq / full_swing_error_sq),
        "sqnr_gain_db": 10.0 * math.log10(standard_error_sq / full_swing_error_sq),
        "standard_max_abs_error": standard_max_error,
        "full_swing_max_abs_error": full_swing_max_error,
    }


def main() -> None:
    args = parse_args()
    documents = [json.loads(Path(path).read_text(encoding="utf-8")) for path in args.inputs]
    variants = [row["variant"] for row in documents[0]["summaries"]]
    by_seed = []
    for path, document in zip(args.inputs, documents):
        rows = {row["variant"]: row for row in document["summaries"]}
        if list(rows) != variants:
            raise ValueError(f"Variant mismatch in {path}")
        seed = int(document["experiment"]["seed"])
        fp_ppl = float(document["experiment"]["fp_reference"]["perplexity"])
        by_seed.append({"seed": seed, "fp_ppl": fp_ppl, "rows": rows})

    aggregate: Dict[str, Any] = {}
    standard_variant = "standard_mxint8_fixed_2x4"
    full_swing_fixed_variant = "full_swing_exact_fixed_2x4"
    for variant in variants:
        ppl = [float(item["rows"][variant]["perplexity"]) for item in by_seed]
        rel_fp = [
            float(item["rows"][variant]["perplexity"]) / float(item["fp_ppl"]) - 1.0
            for item in by_seed
        ]
        delta_standard = [
            float(item["rows"][variant]["perplexity"])
            - float(item["rows"][standard_variant]["perplexity"])
            for item in by_seed
        ]
        rel_standard = [
            float(item["rows"][variant]["perplexity"])
            / float(item["rows"][standard_variant]["perplexity"])
            - 1.0
            for item in by_seed
        ]
        delta_full_swing_fixed = [
            float(item["rows"][variant]["perplexity"])
            - float(item["rows"][full_swing_fixed_variant]["perplexity"])
            for item in by_seed
        ]
        rel_full_swing_fixed = [
            float(item["rows"][variant]["perplexity"])
            / float(item["rows"][full_swing_fixed_variant]["perplexity"])
            - 1.0
            for item in by_seed
        ]
        cycles = [float(item["rows"][variant]["average_digit_cycles"]) for item in by_seed]
        conversions = [float(item["rows"][variant]["adc_conversions"]) for item in by_seed]
        utilization = [float(item["rows"][variant]["adc_code_utilization"]) for item in by_seed]
        modes: Dict[str, list[float]] = {}
        for item in by_seed:
            for mode, fraction in item["rows"][variant]["mode_block_fractions"].items():
                modes.setdefault(mode, []).append(float(fraction))
        aggregate[variant] = {
            "ppl": mean_sd(ppl),
            "relative_ppl_delta_vs_fp": mean_sd(rel_fp),
            "paired_absolute_ppl_delta_vs_standard_mx": mean_sd(delta_standard),
            "paired_relative_ppl_delta_vs_standard_mx": mean_sd(rel_standard),
            "paired_absolute_ppl_delta_vs_full_swing_fixed": mean_sd(
                delta_full_swing_fixed
            ),
            "paired_relative_ppl_delta_vs_full_swing_fixed": mean_sd(
                rel_full_swing_fixed
            ),
            "average_digit_cycles": mean_sd(cycles),
            "adc_conversions": mean_sd(conversions),
            "adc_code_utilization": mean_sd(utilization),
            "mean_mode_block_fractions": {
                mode: float(statistics.mean(values)) for mode, values in sorted(modes.items())
            },
        }

    standard_conversions = aggregate[standard_variant]["adc_conversions"]["mean"]
    for variant in variants:
        aggregate[variant]["adc_conversion_ratio_vs_standard_mx"] = (
            aggregate[variant]["adc_conversions"]["mean"] / standard_conversions
        )

    format_only = None
    if args.format_only_json:
        format_only = json.loads(Path(args.format_only_json).read_text(encoding="utf-8"))

    output = {
        "experiment": {
            "seeds": [item["seed"] for item in by_seed],
            "input_files": [str(Path(path).resolve()) for path in args.inputs],
            "paired_protocol": "same text, FP reference, and seed per row; dynamic radix uses more ADC draws",
            "evidence_level": "mechanism validation on one 31-token sequence across three ADC-noise seeds",
        },
        "aggregate": aggregate,
        "per_seed": [
            {
                "seed": item["seed"],
                "fp_ppl": item["fp_ppl"],
                "ppl": {
                    variant: float(item["rows"][variant]["perplexity"])
                    for variant in variants
                },
            }
            for item in by_seed
        ],
        "weight_quantization": weight_error_statistics(args.config),
        "format_only_diagnostic": format_only,
        "claim_boundary": (
            "The full-swing scale is exact and therefore an upper bound. The 37-dB ADC "
            "results use one text sequence; full benchmark evaluation and finite gain-code "
            "ablation are still required before a paper claim."
        ),
    }

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "aggregate_summary.json"
    json_path.write_text(json.dumps(output, indent=2), encoding="utf-8")

    csv_path = output_dir / "aggregate_summary.csv"
    fields = [
        "variant",
        "ppl_mean",
        "ppl_sample_std",
        "relative_ppl_delta_vs_fp_mean",
        "paired_relative_ppl_delta_vs_standard_mx_mean",
        "paired_relative_ppl_delta_vs_standard_mx_sample_std",
        "paired_relative_ppl_delta_vs_full_swing_fixed_mean",
        "paired_relative_ppl_delta_vs_full_swing_fixed_sample_std",
        "average_digit_cycles_mean",
        "adc_conversion_ratio_vs_standard_mx",
        "adc_code_utilization_mean",
        "mean_mode_block_fractions",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for variant in variants:
            row = aggregate[variant]
            writer.writerow(
                {
                    "variant": variant,
                    "ppl_mean": row["ppl"]["mean"],
                    "ppl_sample_std": row["ppl"]["sample_std"],
                    "relative_ppl_delta_vs_fp_mean": row["relative_ppl_delta_vs_fp"]["mean"],
                    "paired_relative_ppl_delta_vs_standard_mx_mean": row[
                        "paired_relative_ppl_delta_vs_standard_mx"
                    ]["mean"],
                    "paired_relative_ppl_delta_vs_standard_mx_sample_std": row[
                        "paired_relative_ppl_delta_vs_standard_mx"
                    ]["sample_std"],
                    "paired_relative_ppl_delta_vs_full_swing_fixed_mean": row[
                        "paired_relative_ppl_delta_vs_full_swing_fixed"
                    ]["mean"],
                    "paired_relative_ppl_delta_vs_full_swing_fixed_sample_std": row[
                        "paired_relative_ppl_delta_vs_full_swing_fixed"
                    ]["sample_std"],
                    "average_digit_cycles_mean": row["average_digit_cycles"]["mean"],
                    "adc_conversion_ratio_vs_standard_mx": row[
                        "adc_conversion_ratio_vs_standard_mx"
                    ],
                    "adc_code_utilization_mean": row["adc_code_utilization"]["mean"],
                    "mean_mode_block_fractions": json.dumps(
                        row["mean_mode_block_fractions"], sort_keys=True
                    ),
                }
            )
    print(json.dumps(output["aggregate"], indent=2))
    print(f"JSON: {json_path}")
    print(f"CSV:  {csv_path}")


if __name__ == "__main__":
    main()
