"""Combine the previous fixed-2x4 results with sparse dynamic 1/2/4 seeds."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixed-summary", required=True)
    parser.add_argument("sparse_inputs", nargs="+")
    parser.add_argument("--energy-json", required=True)
    parser.add_argument(
        "--output-dir",
        default="absmx_simulator/results/opt125m_full_swing_sparse124_aggregate",
    )
    return parser.parse_args()


def ms(values):
    return {
        "mean": float(statistics.mean(values)),
        "sample_std": float(statistics.stdev(values)) if len(values) > 1 else 0.0,
        "min": float(min(values)),
        "max": float(max(values)),
    }


def main() -> None:
    args = parse_args()
    fixed = json.loads(Path(args.fixed_summary).read_text(encoding="utf-8"))
    sparse_docs = [
        json.loads(Path(path).read_text(encoding="utf-8")) for path in args.sparse_inputs
    ]
    sparse_rows = [doc["summaries"][0] for doc in sparse_docs]
    dynamic_label = str(sparse_rows[0]["variant"])
    if any(str(row["variant"]) != dynamic_label for row in sparse_rows):
        raise ValueError("All sparse inputs must use the same variant")
    standard = fixed["aggregate"]["standard_mxint8_fixed_2x4"]
    full = fixed["aggregate"]["full_swing_exact_fixed_2x4"]
    fixed_by_seed = {int(row["seed"]): row for row in fixed["per_seed"]}
    sparse_seeds = [int(doc["experiment"]["seed"]) for doc in sparse_docs]
    fp_ppl = [float(doc["experiment"]["fp_reference"]["perplexity"]) for doc in sparse_docs]
    ppl = [float(row["perplexity"]) for row in sparse_rows]
    standard_seed_ppl = [
        float(fixed_by_seed[seed]["ppl"]["standard_mxint8_fixed_2x4"])
        for seed in sparse_seeds
    ]
    full_seed_ppl = [
        float(fixed_by_seed[seed]["ppl"]["full_swing_exact_fixed_2x4"])
        for seed in sparse_seeds
    ]
    sparse_summary = {
        "ppl": ms(ppl),
        "relative_ppl_delta_vs_fp": ms([p / f - 1.0 for p, f in zip(ppl, fp_ppl)]),
        "paired_absolute_ppl_delta_vs_standard_mx": ms(
            [p - reference for p, reference in zip(ppl, standard_seed_ppl)]
        ),
        "paired_relative_ppl_delta_vs_standard_mx": ms(
            [p / reference - 1.0 for p, reference in zip(ppl, standard_seed_ppl)]
        ),
        "paired_absolute_ppl_delta_vs_full_swing_fixed": ms(
            [p - reference for p, reference in zip(ppl, full_seed_ppl)]
        ),
        "paired_relative_ppl_delta_vs_full_swing_fixed": ms(
            [p / reference - 1.0 for p, reference in zip(ppl, full_seed_ppl)]
        ),
        "average_digit_cycles": ms([float(row["average_digit_cycles"]) for row in sparse_rows]),
        "adc_conversions": ms([float(row["adc_conversions"]) for row in sparse_rows]),
        "adc_code_utilization": ms([float(row["adc_code_utilization"]) for row in sparse_rows]),
        "mean_mode_block_fractions": {
            mode: float(
                statistics.mean(
                    [float(row["mode_block_fractions"].get(mode, 0.0)) for row in sparse_rows]
                )
            )
            for mode in ("p0_r4", "p8_r1", "p8_r2", "p8_r4")
        },
    }
    sparse_summary["relative_ppl_delta_vs_standard_mean_ppl"] = (
        sparse_summary["ppl"]["mean"] / standard["ppl"]["mean"] - 1.0
    )
    sparse_summary["relative_ppl_delta_vs_full_swing_fixed_mean_ppl"] = (
        sparse_summary["ppl"]["mean"] / full["ppl"]["mean"] - 1.0
    )

    energy = json.loads(Path(args.energy_json).read_text(encoding="utf-8"))
    energy_rows = {
        key: value["summary"] for key, value in energy["results"].items()
    }
    output = {
        "ppl_protocol": {
            "fixed_summary": str(Path(args.fixed_summary).resolve()),
            "sparse_inputs": [str(Path(path).resolve()) for path in args.sparse_inputs],
            "evidence": "one 31-token sequence, three ADC-noise seeds, float32 model",
        },
        "ppl": {
            "fp_reference_mean": float(statistics.mean(fp_ppl)),
            "standard_mxint8_fixed_2x4": standard,
            "full_swing_exact_fixed_2x4": full,
            dynamic_label: sparse_summary,
        },
        "energy": energy_rows,
        "energy_assumptions": energy["assumptions"],
        "claim_boundary": (
            "Sparse thresholds use the mode fractions recorded in the input runs, including "
            "p0_r4 when block Skip is enabled. PPL is exploratory; energy is the existing "
            "calibrated analytic model and excludes exact-scale metadata/gain-code overhead."
        ),
    }
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "sparse124_comparison.json"
    json_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    csv_path = output_dir / "sparse124_comparison.csv"
    fields = [
        "variant",
        "ppl_mean",
        "ppl_sample_std",
        "relative_ppl_delta_vs_fp_mean",
        "relative_ppl_delta_vs_standard_mean_ppl",
        "relative_ppl_delta_vs_full_swing_mean_ppl",
        "average_digit_cycles",
        "adc_conversion_ratio_vs_standard",
        "effective_tops_per_w",
        "prefill_tops_per_w",
        "decode_tops_per_w",
        "mode_fractions",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        rows = [
            (
                "standard_mxint8_fixed_2x4",
                standard,
                energy_rows["standard_mxint8_fixed_2x4"],
                {"p8_r4": 1.0},
            ),
            (
                "full_swing_exact_fixed_2x4",
                full,
                energy_rows["full_swing_exact_fixed_2x4"],
                {"p8_r4": 1.0},
            ),
            (
                dynamic_label,
                sparse_summary,
                energy_rows[dynamic_label],
                sparse_summary["mean_mode_block_fractions"],
            ),
        ]
        for label, ppl_row, energy_row, modes in rows:
            if label.startswith("standard"):
                rel_fp = standard["relative_ppl_delta_vs_fp"]["mean"]
                rel_standard = 0.0
                rel_full = standard["ppl"]["mean"] / full["ppl"]["mean"] - 1.0
                cycles = energy_row["workloads"][0]["average_digit_cycles"]
                conv_ratio = 1.0
            elif label.startswith("full_swing_exact_fixed"):
                rel_fp = full["relative_ppl_delta_vs_fp"]["mean"]
                rel_standard = full["ppl"]["mean"] / standard["ppl"]["mean"] - 1.0
                rel_full = 0.0
                cycles = energy_row["workloads"][0]["average_digit_cycles"]
                conv_ratio = 1.0
            else:
                rel_fp = ppl_row["relative_ppl_delta_vs_fp"]["mean"]
                rel_standard = ppl_row["relative_ppl_delta_vs_standard_mean_ppl"]
                rel_full = ppl_row["relative_ppl_delta_vs_full_swing_fixed_mean_ppl"]
                cycles = ppl_row["average_digit_cycles"]["mean"]
                conv_ratio = energy_row["adc_conversions"] / energy_rows[
                    "standard_mxint8_fixed_2x4"
                ]["adc_conversions"]
            writer.writerow(
                {
                    "variant": label,
                    "ppl_mean": ppl_row["ppl"]["mean"],
                    "ppl_sample_std": ppl_row["ppl"].get("sample_std", 0.0),
                    "relative_ppl_delta_vs_fp_mean": rel_fp,
                    "relative_ppl_delta_vs_standard_mean_ppl": rel_standard,
                    "relative_ppl_delta_vs_full_swing_mean_ppl": rel_full,
                    "average_digit_cycles": cycles,
                    "adc_conversion_ratio_vs_standard": conv_ratio,
                    "effective_tops_per_w": energy_row["effective_tops_per_w"],
                    "prefill_tops_per_w": energy_row["phase"]["prefill"]["effective_tops_per_w"],
                    "decode_tops_per_w": energy_row["phase"]["decode"]["effective_tops_per_w"],
                    "mode_fractions": json.dumps(modes, sort_keys=True),
                }
            )
    print(json.dumps(output, indent=2))
    print(f"JSON: {json_path}")
    print(f"CSV:  {csv_path}")


if __name__ == "__main__":
    main()
