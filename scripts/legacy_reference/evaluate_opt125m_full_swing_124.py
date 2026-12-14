"""Evaluate standard MX, ideal full-swing weights, and full-swing + 1/2/4 scheduling.

The full-swing encoding is an algorithmic upper bound: each nonzero 32-value
weight block receives an exact inverse scale so its largest INT8 mantissa is
127.  A practical design must replace that exact scale with a small gain
codebook and account for its metadata/circuit cost.
"""

from __future__ import annotations

import argparse
import copy
import csv
import gc
import json
from pathlib import Path
from typing import Any, Dict

import torch

from absmx_simulator.accuracy import run_accuracy
from absmx_simulator.config import load_config, validate_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default="absmx_simulator/configs/opt125m_dynamic_e2e.yaml",
        help="Base OPT-125M end-to-end configuration.",
    )
    parser.add_argument("--max-samples", type=int, default=10)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--adc-numeric-model",
        choices=("per_digit_fixed6", "format_only"),
        default="per_digit_fixed6",
    )
    parser.add_argument(
        "--dtype",
        choices=("auto", "float32", "float16", "bfloat16"),
        default="auto",
    )
    parser.add_argument(
        "--transfer-model",
        choices=("paper_sndr_surrogate", "fixed_range_quantizer"),
        default=None,
    )
    parser.add_argument("--paper-sndr-db", type=float, default=None)
    parser.add_argument("--r1-gap-threshold", type=float, default=0.21)
    parser.add_argument("--r2-gap-threshold", type=float, default=1.25)
    parser.add_argument(
        "--block-skip-gap-threshold",
        type=float,
        default=None,
        help=(
            "Skip an output-channel input block when its exponent gap is at or "
            "above this threshold. Omit to keep all blocks active."
        ),
    )
    parser.add_argument(
        "--dynamic-only",
        action="store_true",
        help="Run only the full-swing dynamic 1/2/4 variant; FP reference is still measured.",
    )
    parser.add_argument(
        "--skip-dynamic",
        action="store_true",
        help="Run only the standard/full-swing fixed-2x4 pair (useful for format-only diagnosis).",
    )
    parser.add_argument(
        "--output-dir",
        default="absmx_simulator/results/opt125m_full_swing_124",
    )
    return parser.parse_args()


def variant_config(
    base: Dict[str, Any],
    *,
    weight_encoding: str,
    dynamic_124: bool,
    run_baseline: bool,
    r1_gap_threshold: float = 0.21,
    r2_gap_threshold: float = 1.25,
    block_skip_gap_threshold: float | None = None,
) -> Dict[str, Any]:
    config = copy.deepcopy(base)
    config["accuracy"]["weight_encoding"] = weight_encoding
    config["accuracy"]["run_baseline"] = run_baseline
    config["policy"]["trace_csv"] = None
    config["policy"]["overrides"] = {}
    config["policy"]["default_modes"] = [
        {"precision_bits": 8, "digit_bits": 4, "fraction": 1.0}
    ]
    if dynamic_124:
        config["accuracy"]["policy_mode"] = "importance_rules"
        # Small gap = important = more/narrower ADC slices.  An optional final
        # rule omits the least-important blocks entirely.
        rules = [
            {"min_exponent_gap": float(r2_gap_threshold), "precision_bits": 8, "digit_bits": 4},
            {"min_exponent_gap": float(r1_gap_threshold), "precision_bits": 8, "digit_bits": 2},
            {"min_exponent_gap": 0.0, "precision_bits": 8, "digit_bits": 1},
        ]
        if block_skip_gap_threshold is not None:
            if float(block_skip_gap_threshold) <= float(r2_gap_threshold):
                raise ValueError(
                    "block_skip_gap_threshold must be greater than r2_gap_threshold"
                )
            rules.append(
                {
                    "min_exponent_gap": float(block_skip_gap_threshold),
                    "precision_bits": 0,
                    "digit_bits": 4,
                }
            )
        config["policy"]["importance_rules"] = rules
    else:
        config["accuracy"]["policy_mode"] = "default_precision"
    validate_config(config)
    return config


def average_digit_cycles(mode_fractions: Dict[str, float]) -> float:
    total = 0.0
    for label, fraction in mode_fractions.items():
        # Labels are p{retained bits}_r{digit bits}.
        precision_text, radix_text = label.split("_")
        precision = int(precision_text[1:])
        radix = int(radix_text[1:])
        cycles = 0 if precision == 0 else (precision + radix - 1) // radix
        total += float(fraction) * cycles
    return total


def summarize_case(
    label: str,
    result: Dict[str, Any],
    fp_reference_ppl: float,
    standard_mx_ppl: float | None,
) -> Dict[str, Any]:
    scheduled = result["scheduled_mxint8"]
    stats = result["scheduler_stats"]
    mode_fractions = stats["mode_block_fractions"]
    ppl = float(scheduled["perplexity"])
    return {
        "variant": label,
        "weight_encoding": result["modeling_status"]["weight_encoding"],
        "policy_mode": (
            "dynamic_124_skip"
            if any(label.startswith("p0_") for label in mode_fractions)
            else ("dynamic_124" if len(mode_fractions) > 1 else "fixed_2x4")
        ),
        "perplexity": ppl,
        "absolute_ppl_delta_vs_fp": ppl - fp_reference_ppl,
        "relative_ppl_delta_vs_fp": ppl / fp_reference_ppl - 1.0,
        "absolute_ppl_delta_vs_standard_mx": (
            None if standard_mx_ppl is None else ppl - standard_mx_ppl
        ),
        "relative_ppl_delta_vs_standard_mx": (
            None if standard_mx_ppl is None else ppl / standard_mx_ppl - 1.0
        ),
        "prediction_tokens": int(scheduled["prediction_tokens"]),
        "samples": int(scheduled["samples"]),
        "average_digit_cycles": average_digit_cycles(mode_fractions),
        "mode_block_fractions": mode_fractions,
        "adc_conversions": float(stats["fixed_adc_stats"]["adc_conversions"]),
        "adc_code_utilization": float(stats["fixed_adc_stats"]["code_utilization"]),
        "partial_adc_sqnr_db": float(stats["fixed_adc_stats"]["partial_adc_sqnr_db"]),
        "adc_saturation_rate": float(stats["fixed_adc_stats"]["saturation_rate"]),
    }


def main() -> None:
    args = parse_args()
    base = load_config(args.config)
    base["accuracy"]["max_samples"] = int(args.max_samples)
    base["accuracy"]["max_length"] = int(args.max_length)
    base["accuracy"]["seed"] = int(args.seed)
    base["accuracy"]["dtype"] = str(args.dtype)
    base["accuracy"]["scope"] = "ffn"
    base["accuracy"]["quantize_weights"] = True
    base["accuracy"]["adc_numeric_model"] = str(args.adc_numeric_model)
    if args.transfer_model is not None:
        base["fixed_adc_model"]["transfer_model"] = str(args.transfer_model)
    if args.paper_sndr_db is not None:
        base["fixed_adc_model"]["paper_sndr_db"] = float(args.paper_sndr_db)

    specifications = [
        (
            "standard_mxint8_fixed_2x4",
            {"weight_encoding": "e8m0", "dynamic_124": False, "run_baseline": True},
        ),
        (
            "full_swing_exact_fixed_2x4",
            {"weight_encoding": "full_swing_exact", "dynamic_124": False, "run_baseline": False},
        ),
        (
            "full_swing_exact_dynamic_124",
            {"weight_encoding": "full_swing_exact", "dynamic_124": True, "run_baseline": False},
        ),
    ]
    if args.dynamic_only:
        dynamic_label = (
            "full_swing_exact_sparse_dynamic_124_skip"
            if args.block_skip_gap_threshold is not None
            else "full_swing_exact_sparse_dynamic_124"
        )
        specifications = [
            (
                dynamic_label,
                {
                    "weight_encoding": "full_swing_exact",
                    "dynamic_124": True,
                    "run_baseline": True,
                },
            )
        ]
    if args.skip_dynamic:
        specifications = specifications[:2]
    elif args.adc_numeric_model != "per_digit_fixed6":
        raise ValueError("dynamic per-output 1/2/4 scheduling requires per_digit_fixed6")

    cases: Dict[str, Any] = {}
    summaries = []
    fp_reference = None
    standard_mx_ppl = None
    for label, options in specifications:
        print(f"Running {label} ...", flush=True)
        config = variant_config(
            base,
            **options,
            r1_gap_threshold=float(args.r1_gap_threshold),
            r2_gap_threshold=float(args.r2_gap_threshold),
            block_skip_gap_threshold=args.block_skip_gap_threshold,
        )
        result = run_accuracy(config)
        cases[label] = result
        if result.get("baseline") is not None:
            fp_reference = result["baseline"]
        if fp_reference is None:
            raise RuntimeError("The first variant must produce the FP reference")
        summary = summarize_case(
            label,
            result,
            float(fp_reference["perplexity"]),
            standard_mx_ppl,
        )
        if standard_mx_ppl is None:
            standard_mx_ppl = float(summary["perplexity"])
            summary["absolute_ppl_delta_vs_standard_mx"] = 0.0
            summary["relative_ppl_delta_vs_standard_mx"] = 0.0
        summaries.append(summary)
        print(
            f"Completed {label}: PPL={summary['perplexity']:.6f}, "
            f"avg_cycles={summary['average_digit_cycles']:.4f}",
            flush=True,
        )
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    document = {
        "experiment": {
            "model": "OPT-125M local checkpoint",
            "scope": "all 12 FC1 and 12 FC2 layers",
            "max_samples": int(args.max_samples),
            "max_length": int(args.max_length),
            "seed": int(args.seed),
            "fixed_adc_bits": int(base["hardware"]["fixed_adc_bits"]),
            "adc_transfer_model": base["fixed_adc_model"]["transfer_model"],
            "paper_sndr_db": float(base["fixed_adc_model"]["paper_sndr_db"]),
            "fp_reference": fp_reference,
            "full_swing_definition": (
                "ideal exact per-block inverse scale; every nonzero 32-value weight block "
                "uses |q|max=127; this is an upper bound before gain-code quantization"
            ),
            "dynamic_124_definition": (
                "effective weight log2(scale) plus activation E8M0 exponent; within each "
                f"up-to-32-block output-channel group, gap<{args.r1_gap_threshold} uses 8x1b, "
                f"{args.r1_gap_threshold}<=gap<{args.r2_gap_threshold} uses 4x2b, and "
                + (
                    f"{args.r2_gap_threshold}<=gap<{args.block_skip_gap_threshold} uses 2x4b, "
                    f"and gap>={args.block_skip_gap_threshold} is skipped"
                    if args.block_skip_gap_threshold is not None
                    else f"gap>={args.r2_gap_threshold} uses 2x4b; no skip"
                )
            ),
        },
        "summaries": summaries,
        "cases": cases,
        "claim_boundary": (
            "Exploratory simulator result, not silicon measurement. Exact inverse block "
            "scales are an algorithmic upper bound and require a codebook/metadata ablation."
        ),
    }
    json_path = output_dir / "full_swing_124_ppl.json"
    json_path.write_text(json.dumps(document, indent=2), encoding="utf-8")

    csv_path = output_dir / "full_swing_124_ppl.csv"
    scalar_fields = [
        "variant",
        "weight_encoding",
        "policy_mode",
        "perplexity",
        "absolute_ppl_delta_vs_fp",
        "relative_ppl_delta_vs_fp",
        "absolute_ppl_delta_vs_standard_mx",
        "relative_ppl_delta_vs_standard_mx",
        "prediction_tokens",
        "samples",
        "average_digit_cycles",
        "adc_conversions",
        "adc_code_utilization",
        "partial_adc_sqnr_db",
        "adc_saturation_rate",
        "mode_block_fractions",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=scalar_fields)
        writer.writeheader()
        for row in summaries:
            exported = dict(row)
            exported["mode_block_fractions"] = json.dumps(
                exported["mode_block_fractions"], sort_keys=True
            )
            writer.writerow(exported)

    print(json.dumps({"fp_reference": fp_reference, "summaries": summaries}, indent=2))
    print(f"JSON: {json_path}")
    print(f"CSV:  {csv_path}")


if __name__ == "__main__":
    main()
