"""Estimate calibrated absMX energy/throughput for the sparse 1/2/4 policy."""

from __future__ import annotations

import argparse
import copy
import csv
import json
from pathlib import Path
from typing import Any, Dict, Iterable

from absmx_simulator.config import load_config
from absmx_simulator.hardware import run_analytic


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "sparse_inputs",
        nargs="+",
        help="Sparse dynamic full_swing_124_ppl.json files from multiple seeds.",
    )
    parser.add_argument(
        "--config",
        default="absmx_simulator/configs/opt125m_dynamic_e2e.yaml",
    )
    parser.add_argument(
        "--output-dir",
        default="absmx_simulator/results/opt125m_full_swing_sparse124_energy",
    )
    parser.add_argument(
        "--skip-cache-traffic",
        action="store_true",
        help=(
            "Suppress both activation and weight cache/register transfers for skipped "
            "blocks in prefill and decode. Output writes and exponent reads remain."
        ),
    )
    return parser.parse_args()


def merge_kind_modes(documents: Iterable[Dict[str, Any]]) -> Dict[str, list[Dict[str, float]]]:
    totals: Dict[str, Dict[str, float]] = {"fc1": {}, "fc2": {}}
    for document in documents:
        case = next(iter(document["cases"].values()))
        layer_counts = case["scheduler_stats"]["layer_mode_block_counts"]
        for layer_name, counts in layer_counts.items():
            kind = "fc1" if layer_name.lower().endswith("fc1") else "fc2"
            for mode_name, count in counts.items():
                precision_text, digit_text = mode_name.split("_")
                key = f"p{int(precision_text[1:])}_r{int(digit_text[1:])}"
                totals[kind][key] = totals[kind].get(key, 0.0) + float(count)
    result: Dict[str, list[Dict[str, float]]] = {}
    for kind, counts in totals.items():
        total = sum(counts.values())
        result[kind] = []
        for mode_name, count in sorted(counts.items()):
            precision_text, digit_text = mode_name.split("_")
            result[kind].append(
                {
                    "precision_bits": int(precision_text[1:]),
                    "digit_bits": int(digit_text[1:]),
                    "fraction": count / total if total else 0.0,
                }
            )
    return result


def make_config(base: Dict[str, Any], modes: Dict[str, list[Dict[str, float]]] | None):
    config = copy.deepcopy(base)
    config["accuracy"]["run_baseline"] = False
    config["accuracy"]["policy_mode"] = "default_precision"
    config["policy"]["trace_csv"] = None
    config["policy"]["overrides"] = {}
    config["policy"]["default_modes"] = [
        {"precision_bits": 8, "digit_bits": 4, "fraction": 1.0}
    ]
    if modes:
        config["policy"]["overrides"] = modes
    return config


def summarize(label: str, analytic: Dict[str, Any]) -> Dict[str, Any]:
    summary = analytic["summary"]
    phases = {row["phase"]: row for row in summary["phase_summaries"]}
    return {
        "variant": label,
        "total_energy_j": summary["total_energy_j"],
        "latency_s": summary["estimated_latency_s"],
        "effective_tops_per_w": summary["effective_tops_per_w"],
        "effective_tops": summary["effective_tops"],
        "average_power_w": summary["average_power_w"],
        "adc_conversions": summary["adc_conversions"],
        "chip_sram_energy_j": summary["chip_sram_energy_fj"] * 1.0e-15,
        "tile_reg_energy_j": summary["tile_reg_energy_fj"] * 1.0e-15,
        "cache_and_tile_data_energy_j": (
            summary["chip_sram_energy_fj"] + summary["tile_reg_energy_fj"]
        ) * 1.0e-15,
        "chip_traffic_reduction_fraction": summary["chip_traffic_reduction_fraction"],
        "tile_traffic_reduction_fraction": summary["tile_traffic_reduction_fraction"],
        "phase": {
                phase: {
                    "energy_j": phases[phase]["energy_j"],
                    "effective_tops_per_w": phases[phase]["effective_tops_per_w"],
                "phase_target_tops_per_w": phases[phase]["paper_anchor_tops_per_w"],
            }
            for phase in ("prefill", "decode")
            if phase in phases
        },
        "workloads": [
            {
                "name": row["name"],
                "average_digit_cycles": row["average_digit_cycles"],
                "active_fraction": row["active_fraction"],
                "skip_fraction": row["skip_fraction"],
                "effective_tops_per_w": row["effective_tops_per_w"],
                "latency_s": row["latency_s"],
                "chip_sram_bits": row["chip_sram_bits"],
                "baseline_chip_bits": row["baseline_chip_bits"],
                "tile_reg_bits": row["tile_reg_bits"],
                "baseline_tile_bits": row["baseline_tile_bits"],
                "mode_distribution": row["modes"],
            }
            for row in analytic["workloads"]
        ],
    }


def main() -> None:
    args = parse_args()
    base = load_config(args.config)
    if args.skip_cache_traffic:
        # The proposed admission controller prevents skipped activation/weight
        # blocks from being transferred into either the chip cache or tile
        # registers. Shared exponents are still read to make the decision, and
        # output traffic remains because every output channel is produced.
        base["dataflow"]["pack_retained_activation_bits"] = True
        base["dataflow"]["weight_prune_efficiency"] = {
            "prefill": 1.0,
            "decode": 1.0,
        }
    sparse_documents = [
        json.loads(Path(path).read_text(encoding="utf-8")) for path in args.sparse_inputs
    ]
    sparse_modes = merge_kind_modes(sparse_documents)
    has_skip = any(
        int(mode["precision_bits"]) == 0
        for modes in sparse_modes.values()
        for mode in modes
    )
    dynamic_label = (
        "full_swing_exact_sparse_dynamic_124_skip"
        if has_skip
        else "full_swing_exact_sparse_dynamic_124"
    )
    variants = [
        ("standard_mxint8_fixed_2x4", make_config(base, None)),
        ("full_swing_exact_fixed_2x4", make_config(base, None)),
        (dynamic_label, make_config(base, sparse_modes)),
    ]
    results = {}
    for label, config in variants:
        analytic = run_analytic(config)
        results[label] = {
            "config_modes": config["policy"]["overrides"] or config["policy"]["default_modes"],
            "analytic": analytic,
            "summary": summarize(label, analytic),
        }

    baseline = results["standard_mxint8_fixed_2x4"]["summary"]
    for label, result in results.items():
        summary = result["summary"]
        summary["energy_ratio_vs_standard"] = (
            summary["total_energy_j"] / baseline["total_energy_j"]
        )
        summary["throughput_per_w_ratio_vs_standard"] = (
            summary["effective_tops_per_w"] / baseline["effective_tops_per_w"]
        )
        for phase in ("prefill", "decode"):
            if phase in summary["phase"] and phase in baseline["phase"]:
                summary["phase"][phase]["tops_per_w_ratio_vs_standard"] = (
                    summary["phase"][phase]["effective_tops_per_w"]
                    / baseline["phase"][phase]["effective_tops_per_w"]
                )

    output = {
        "inputs": [str(Path(path).resolve()) for path in args.sparse_inputs],
        "mode_source": sparse_modes,
        "assumptions": {
            "calibration": "existing absMX phase anchors: prefill 21.50 TOPS/W, decode 1.45 TOPS/W",
            "full_swing_metadata": "not included; exact inverse scale is an algorithmic upper bound",
            "scheduler_overhead": "existing zero-energy/zero-area lower-bound assumptions retained",
            "weight_update": "fixed resident-weight workload model; full-swing gain metadata overhead is TBD",
            "skip_cache_traffic": (
                "enabled: skipped activation and weight blocks suppress chip-cache and "
                "tile-register traffic in both prefill and decode; output traffic and "
                "shared-exponent admission reads remain"
                if args.skip_cache_traffic
                else "disabled"
            ),
        },
        "results": results,
    }
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "sparse124_energy.json"
    json_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    csv_path = output_dir / "sparse124_energy.csv"
    fields = [
        "variant",
        "total_energy_j",
        "latency_s",
        "effective_tops_per_w",
        "energy_ratio_vs_standard",
        "throughput_per_w_ratio_vs_standard",
        "prefill_tops_per_w",
        "prefill_ratio_vs_standard",
        "decode_tops_per_w",
        "decode_ratio_vs_standard",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for label, result in results.items():
            summary = result["summary"]
            writer.writerow(
                {
                    "variant": label,
                    "total_energy_j": summary["total_energy_j"],
                    "latency_s": summary["latency_s"],
                    "effective_tops_per_w": summary["effective_tops_per_w"],
                    "energy_ratio_vs_standard": summary["energy_ratio_vs_standard"],
                    "throughput_per_w_ratio_vs_standard": summary[
                        "throughput_per_w_ratio_vs_standard"
                    ],
                    "prefill_tops_per_w": summary["phase"]["prefill"]["effective_tops_per_w"],
                    "prefill_ratio_vs_standard": summary["phase"]["prefill"][
                        "tops_per_w_ratio_vs_standard"
                    ],
                    "decode_tops_per_w": summary["phase"]["decode"]["effective_tops_per_w"],
                    "decode_ratio_vs_standard": summary["phase"]["decode"][
                        "tops_per_w_ratio_vs_standard"
                    ],
                }
            )
    print(json.dumps({label: result["summary"] for label, result in results.items()}, indent=2))
    print(f"JSON: {json_path}")
    print(f"CSV:  {csv_path}")


if __name__ == "__main__":
    main()
