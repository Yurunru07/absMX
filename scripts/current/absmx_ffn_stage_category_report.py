#!/usr/bin/env python3
"""Generate per-layer, per-stage categorized FFN energy report."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

from absmx_power_model import (
    DataflowConfig,
    EnergyParams,
    FJ_TO_J,
    HardwareConfig,
    MatmulWorkload,
    OPT_CONFIGS,
    estimate_matmul_energy,
    fmt_energy_j,
)


@dataclass
class StageCategoryEnergy:
    layer: int
    stage: str
    useful_ops: int = 0
    macro_invocations: int = 0
    skipped_macro_invocations: int = 0
    weight_update_count: int = 0
    input_update_count: int = 0
    cim_macro_energy_fj: float = 0.0
    chip_bias_energy_fj: float = 0.0
    cache_energy_fj: float = 0.0
    cache_bits: int = 0
    bpu_tile_other_energy_fj: float = 0.0

    def add(self, row, args: argparse.Namespace) -> None:
        self.useful_ops += row.useful_ops
        self.macro_invocations += row.macro_invocations
        self.skipped_macro_invocations += row.skipped_macro_invocations
        self.weight_update_count += row.weight_update_count
        self.input_update_count += row.input_update_count
        self.cim_macro_energy_fj += row.cim_macro_energy_fj
        self.chip_bias_energy_fj += (
            row.numeric_weight_update_energy_fj
            + row.numeric_input_update_energy_fj
        )
        if args.cache_chain_fj_per_bit is None:
            self.cache_energy_fj += row.chip_sram_energy_fj + row.tile_reg_energy_fj
            self.cache_bits += row.chip_sram_bits + row.tile_reg_bits
        else:
            if args.cache_chain_bit_source == "tile":
                bits = row.tile_reg_bits
            elif args.cache_chain_bit_source == "chip":
                bits = row.chip_sram_bits
            elif args.cache_chain_bit_source == "chip_plus_tile":
                bits = row.chip_sram_bits + row.tile_reg_bits
            else:
                raise ValueError(f"Unsupported cache bit source: {args.cache_chain_bit_source}")
            self.cache_bits += bits
            self.cache_energy_fj += bits * args.cache_chain_fj_per_bit
        self.bpu_tile_other_energy_fj += row.tile_other_energy_fj

    @property
    def total_energy_fj(self) -> float:
        return (
            self.cim_macro_energy_fj
            + self.chip_bias_energy_fj
            + self.cache_energy_fj
            + self.bpu_tile_other_energy_fj
        )

    @property
    def total_energy_j(self) -> float:
        return self.total_energy_fj * FJ_TO_J

    @property
    def tops_per_w(self) -> float:
        if self.total_energy_j == 0:
            return 0.0
        return (self.useful_ops / self.total_energy_j) / 1e12


def load_skip_rates(path: Path | None) -> Dict[Tuple[int, str], float]:
    if path is None or not path.exists():
        return {}
    rates: Dict[Tuple[int, str], float] = {}
    with path.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rates[(int(row["layer"]), row["linear"])] = float(row["skip_rate"])
    return rates


def build_stage_workloads(layer: int, stage: str, h: int, f: int, args: argparse.Namespace) -> List[MatmulWorkload]:
    if stage == "prefill":
        m = args.seq_len * args.batch_size
        return [
            MatmulWorkload(f"layer{layer:02d}.prefill.fc1", m=m, k=h, n=f, repetitions=1, kind="ffn_gemm"),
            MatmulWorkload(f"layer{layer:02d}.prefill.fc2", m=m, k=f, n=h, repetitions=1, kind="ffn_gemm"),
        ]
    if stage == "decode":
        reps = args.generated_tokens * args.batch_size
        return [
            MatmulWorkload(f"layer{layer:02d}.decode.fc1", m=1, k=h, n=f, repetitions=reps, kind="ffn_gemv"),
            MatmulWorkload(f"layer{layer:02d}.decode.fc2", m=1, k=f, n=h, repetitions=reps, kind="ffn_gemv"),
        ]
    raise ValueError(f"Unsupported stage: {stage}")


def estimate(args: argparse.Namespace) -> List[StageCategoryEnergy]:
    opt = OPT_CONFIGS[args.model]
    hw = HardwareConfig(
        tile_k=args.tile_k,
        tile_n=args.tile_n,
        macros_per_tile=args.macros_per_tile,
        chip_tiles=args.chip_tiles,
        resident_k=args.resident_k,
        resident_n=args.resident_n,
        cycles_per_tile_invocation=args.cycles_per_tile,
        frequency_hz=args.frequency_hz,
    )
    dataflow = DataflowConfig(
        chip_traffic_model=args.chip_traffic_model,
        input_bits=args.input_bits,
        weight_bits=args.weight_bits,
        output_bits=args.output_bits,
        scale_bits=args.scale_bits,
        mx_block_size=args.mx_block_size,
        include_mx_scale_bits=args.include_mx_scales,
        weight_reuse_across_m=args.weight_reuse_across_m,
    )
    skip_rates = load_skip_rates(args.skip_csv)

    rows: List[StageCategoryEnergy] = []
    for layer in range(opt.num_layers):
        for stage in ("prefill", "decode"):
            if args.mode != "both" and args.mode != stage:
                continue
            row = StageCategoryEnergy(layer=layer, stage=stage)
            for workload in build_stage_workloads(layer, stage, opt.hidden_size, opt.ffn_dim, args):
                linear = "fc1" if ".fc1" in workload.name else "fc2"
                energy = EnergyParams(
                    chip_sram_rw_per_bit_fj=args.sram_rw_fj_per_bit,
                    tile_reg_write_per_bit_fj=args.tile_reg_write_fj_per_bit,
                    cim_macro_compute_fj=args.cim_macro_compute_fj,
                    tile_other_compute_fj=args.tile_other_compute_fj,
                    numeric_weight_update_per_window_fj=args.numeric_weight_update_fj_per_window,
                    numeric_input_update_per_vector_fj=args.numeric_input_update_fj_per_vector,
                    fc1_skip_rate=skip_rates.get((layer, "fc1"), 0.0) if linear == "fc1" else 0.0,
                    fc2_skip_rate=skip_rates.get((layer, "fc2"), 0.0) if linear == "fc2" else 0.0,
                )
                row.add(estimate_matmul_energy(workload, hw, energy, dataflow), args)
            rows.append(row)
    return rows


def row_to_dict(row: StageCategoryEnergy, total_fj: float) -> Dict[str, float | int | str]:
    total = row.total_energy_fj

    def pct(value: float) -> float:
        return 100.0 * value / total if total else 0.0

    return {
        "layer": row.layer,
        "stage": row.stage,
        "useful_ops": row.useful_ops,
        "macro_invocations": row.macro_invocations,
        "skipped_macro_invocations": row.skipped_macro_invocations,
        "skip_percent": 100.0 * row.skipped_macro_invocations / row.macro_invocations
        if row.macro_invocations
        else 0.0,
        "weight_update_count": row.weight_update_count,
        "input_update_count": row.input_update_count,
        "total_energy_mj": total * FJ_TO_J * 1e3,
        "energy_percent_of_report": 100.0 * total / total_fj if total_fj else 0.0,
        "cim_macro_mj": row.cim_macro_energy_fj * FJ_TO_J * 1e3,
        "chip_bias_mj": row.chip_bias_energy_fj * FJ_TO_J * 1e3,
        "cache_mj": row.cache_energy_fj * FJ_TO_J * 1e3,
        "cache_bits": row.cache_bits,
        "bpu_tile_other_mj": row.bpu_tile_other_energy_fj * FJ_TO_J * 1e3,
        "cim_macro_percent": pct(row.cim_macro_energy_fj),
        "chip_bias_percent": pct(row.chip_bias_energy_fj),
        "cache_percent": pct(row.cache_energy_fj),
        "bpu_tile_other_percent": pct(row.bpu_tile_other_energy_fj),
        "tops_per_w": row.tops_per_w,
    }


def write_outputs(rows: List[StageCategoryEnergy], args: argparse.Namespace) -> None:
    total_fj = sum(row.total_energy_fj for row in rows)
    data = [row_to_dict(row, total_fj) for row in rows]
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0].keys()))
            writer.writeheader()
            writer.writerows(data)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(data, indent=2), encoding="utf-8")


def print_report(rows: List[StageCategoryEnergy]) -> None:
    total_fj = sum(row.total_energy_fj for row in rows)
    total_ops = sum(row.useful_ops for row in rows)
    total_j = total_fj * FJ_TO_J
    skipped = sum(row.skipped_macro_invocations for row in rows)
    macros = sum(row.macro_invocations for row in rows)
    print("OPT FFN stage-category energy report")
    print("=" * 120)
    print(f"Rows:            {len(rows)}")
    print(f"Useful ops:      {total_ops:,}")
    print(f"Total energy:    {fmt_energy_j(total_j)}")
    print(f"Effective TOPS/W:{(total_ops / total_j) / 1e12:.4f}")
    print(f"Skipped blocks:  {skipped:,} / {macros:,} ({skipped / macros:.4%})")
    print()
    print(
        f"{'Layer':>5} {'Stage':>8} {'Total(mJ)':>10} {'CIM':>10} "
        f"{'ChipBIA':>10} {'Cache':>10} {'BPU/Other':>10} {'Skip':>8} {'TOPS/W':>8}"
    )
    print("-" * 120)
    for row in rows:
        print(
            f"{row.layer:5d} {row.stage:>8s} "
            f"{row.total_energy_j * 1e3:10.6f} "
            f"{row.cim_macro_energy_fj * FJ_TO_J * 1e3:10.6f} "
            f"{row.chip_bias_energy_fj * FJ_TO_J * 1e3:10.6f} "
            f"{row.cache_energy_fj * FJ_TO_J * 1e3:10.6f} "
            f"{row.bpu_tile_other_energy_fj * FJ_TO_J * 1e3:10.6f} "
            f"{row.skipped_macro_invocations / row.macro_invocations:7.3%} "
            f"{row.tops_per_w:8.4f}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate categorized per-layer prefill/decode FFN energy report.")
    parser.add_argument("--model", choices=sorted(OPT_CONFIGS), default="opt-350m")
    parser.add_argument("--mode", choices=["prefill", "decode", "both"], default="both")
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--generated-tokens", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--skip-csv", type=Path, default=None)

    parser.add_argument("--sram-rw-fj-per-bit", type=float, default=30.9425)
    parser.add_argument("--tile-reg-write-fj-per-bit", type=float, default=3.587)
    parser.add_argument(
        "--cache-chain-fj-per-bit",
        type=float,
        default=None,
        help=(
            "Override cache energy with a single full-chain per-bit value. "
            "Use 4000 for 4 pJ/bit."
        ),
    )
    parser.add_argument(
        "--cache-chain-bit-source",
        choices=["tile", "chip", "chip_plus_tile"],
        default="tile",
        help=(
            "Bit count used with --cache-chain-fj-per-bit. 'tile' counts data "
            "that reaches tile buffer/CIM and avoids double-counting chip and tile levels."
        ),
    )
    parser.add_argument("--cim-macro-compute-fj", type=float, default=82664.7)
    parser.add_argument("--tile-other-compute-fj", type=float, default=79628.0)
    parser.add_argument("--numeric-weight-update-fj-per-window", type=float, default=64 * 50994.0)
    parser.add_argument("--numeric-input-update-fj-per-vector", type=float, default=50994.0)

    parser.add_argument("--chip-traffic-model", choices=["logical", "tile", "resident"], default="resident")
    parser.add_argument("--input-bits", type=int, default=8)
    parser.add_argument("--weight-bits", type=int, default=8)
    parser.add_argument("--output-bits", type=int, default=16)
    parser.add_argument("--scale-bits", type=int, default=8)
    parser.add_argument("--mx-block-size", type=int, default=32)
    parser.add_argument("--include-mx-scales", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--weight-reuse-across-m", action=argparse.BooleanOptionalAction, default=True)

    parser.add_argument("--tile-k", type=int, default=256)
    parser.add_argument("--tile-n", type=int, default=16)
    parser.add_argument("--macros-per-tile", type=int, default=8)
    parser.add_argument("--chip-tiles", type=int, default=16)
    parser.add_argument("--resident-k", type=int, default=1024)
    parser.add_argument("--resident-n", type=int, default=64)
    parser.add_argument("--cycles-per-tile", type=int, default=47)
    parser.add_argument("--frequency-hz", type=float, default=1.0e9)

    parser.add_argument("--csv", type=Path, default=None)
    parser.add_argument("--json", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = estimate(args)
    print_report(rows)
    write_outputs(rows, args)
    if args.csv:
        print()
        print(f"Wrote CSV: {args.csv}")
    if args.json:
        print(f"Wrote JSON: {args.json}")


if __name__ == "__main__":
    main()
