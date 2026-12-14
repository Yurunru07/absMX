#!/usr/bin/env python3
"""Generate a per-layer FFN energy report for absMX OPT inference."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Tuple

from absmx_power_model import (
    DataflowConfig,
    EnergyParams,
    HardwareConfig,
    MatmulWorkload,
    OPT_CONFIGS,
    estimate_matmul_energy,
    fmt_energy_j,
    FJ_TO_J,
)


@dataclass
class LayerEnergy:
    layer: int
    useful_ops: int = 0
    tile_invocations: int = 0
    macro_invocations: int = 0
    skipped_macro_invocations: int = 0
    weight_update_count: int = 0
    input_update_count: int = 0
    total_energy_fj: float = 0.0
    cim_macro_energy_fj: float = 0.0
    tile_other_energy_fj: float = 0.0
    chip_sram_energy_fj: float = 0.0
    tile_reg_energy_fj: float = 0.0
    numeric_weight_update_energy_fj: float = 0.0
    numeric_input_update_energy_fj: float = 0.0

    def add(self, row) -> None:
        self.useful_ops += row.useful_ops
        self.tile_invocations += row.tile_invocations
        self.macro_invocations += row.macro_invocations
        self.skipped_macro_invocations += row.skipped_macro_invocations
        self.weight_update_count += row.weight_update_count
        self.input_update_count += row.input_update_count
        self.total_energy_fj += row.total_energy_fj
        self.cim_macro_energy_fj += row.cim_macro_energy_fj
        self.tile_other_energy_fj += row.tile_other_energy_fj
        self.chip_sram_energy_fj += row.chip_sram_energy_fj
        self.tile_reg_energy_fj += row.tile_reg_energy_fj
        self.numeric_weight_update_energy_fj += row.numeric_weight_update_energy_fj
        self.numeric_input_update_energy_fj += row.numeric_input_update_energy_fj

    @property
    def total_energy_j(self) -> float:
        return self.total_energy_fj * FJ_TO_J

    @property
    def tops_per_w(self) -> float:
        if self.total_energy_fj == 0:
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


def build_layer_workloads(layer: int, h: int, f: int, args: argparse.Namespace) -> List[MatmulWorkload]:
    workloads: List[MatmulWorkload] = []
    if args.mode in ("prefill", "both"):
        m = args.seq_len * args.batch_size
        workloads.extend(
            [
                MatmulWorkload(f"layer{layer:02d}.prefill.fc1", m=m, k=h, n=f, repetitions=1, kind="ffn_gemm"),
                MatmulWorkload(f"layer{layer:02d}.prefill.fc2", m=m, k=f, n=h, repetitions=1, kind="ffn_gemm"),
            ]
        )
    if args.mode in ("decode", "both"):
        reps = args.generated_tokens * args.batch_size
        workloads.extend(
            [
                MatmulWorkload(f"layer{layer:02d}.decode.fc1", m=1, k=h, n=f, repetitions=reps, kind="ffn_gemv"),
                MatmulWorkload(f"layer{layer:02d}.decode.fc2", m=1, k=f, n=h, repetitions=reps, kind="ffn_gemv"),
            ]
        )
    return workloads


def estimate(args: argparse.Namespace) -> List[LayerEnergy]:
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

    layers: List[LayerEnergy] = []
    for layer in range(opt.num_layers):
        layer_energy = LayerEnergy(layer=layer)
        for workload in build_layer_workloads(layer, opt.hidden_size, opt.ffn_dim, args):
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
            layer_energy.add(estimate_matmul_energy(workload, hw, energy, dataflow))
        layers.append(layer_energy)
    return layers


def write_outputs(layers: List[LayerEnergy], args: argparse.Namespace) -> None:
    total_energy = sum(layer.total_energy_fj for layer in layers)
    rows = []
    for layer in layers:
        pct = 100.0 * layer.total_energy_fj / total_energy if total_energy else 0.0
        rows.append(
            {
                **asdict(layer),
                "total_energy_j": layer.total_energy_j,
                "total_energy_mj": layer.total_energy_j * 1e3,
                "energy_percent": pct,
                "tops_per_w": layer.tops_per_w,
                "cim_percent": 100.0 * layer.cim_macro_energy_fj / layer.total_energy_fj,
                "tile_other_percent": 100.0 * layer.tile_other_energy_fj / layer.total_energy_fj,
                "chip_sram_percent": 100.0 * layer.chip_sram_energy_fj / layer.total_energy_fj,
                "tile_reg_percent": 100.0 * layer.tile_reg_energy_fj / layer.total_energy_fj,
                "numeric_weight_update_percent": (
                    100.0 * layer.numeric_weight_update_energy_fj / layer.total_energy_fj
                ),
                "numeric_input_update_percent": (
                    100.0 * layer.numeric_input_update_energy_fj / layer.total_energy_fj
                ),
            }
        )

    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(rows, indent=2), encoding="utf-8")


def print_report(layers: List[LayerEnergy]) -> None:
    total_fj = sum(layer.total_energy_fj for layer in layers)
    useful_ops = sum(layer.useful_ops for layer in layers)
    skipped = sum(layer.skipped_macro_invocations for layer in layers)
    macros = sum(layer.macro_invocations for layer in layers)
    weight_updates = sum(layer.weight_update_count for layer in layers)
    input_updates = sum(layer.input_update_count for layer in layers)
    print("OPT FFN per-layer energy report")
    print("=" * 132)
    print(f"Layers:          {len(layers)}")
    print(f"Useful ops:      {useful_ops:,}")
    print(f"Total energy:    {fmt_energy_j(total_fj * FJ_TO_J)}")
    print(f"Effective TOPS/W:{(useful_ops / (total_fj * FJ_TO_J)) / 1e12:.4f}")
    print(f"Skipped blocks:  {skipped:,} / {macros:,} ({skipped / macros:.4%})")
    print(f"Weight updates:  {weight_updates:,}")
    print(f"Input updates:   {input_updates:,}")
    print()
    print(
        f"{'Layer':>5} {'Energy(mJ)':>12} {'Share':>8} {'CIM':>8} "
        f"{'Other':>8} {'ChipSRAM':>9} {'TileReg':>8} {'WgtUpd':>8} "
        f"{'InUpd':>8} {'Skip':>10} {'TOPS/W':>8}"
    )
    print("-" * 132)
    for layer in layers:
        share = 100.0 * layer.total_energy_fj / total_fj
        cim = 100.0 * layer.cim_macro_energy_fj / layer.total_energy_fj
        other = 100.0 * layer.tile_other_energy_fj / layer.total_energy_fj
        sram = 100.0 * layer.chip_sram_energy_fj / layer.total_energy_fj
        reg = 100.0 * layer.tile_reg_energy_fj / layer.total_energy_fj
        weight_update = 100.0 * layer.numeric_weight_update_energy_fj / layer.total_energy_fj
        input_update = 100.0 * layer.numeric_input_update_energy_fj / layer.total_energy_fj
        skip_rate = layer.skipped_macro_invocations / layer.macro_invocations if layer.macro_invocations else 0.0
        print(
            f"{layer.layer:5d} {layer.total_energy_j * 1e3:12.6f} {share:7.3f}% "
            f"{cim:7.2f}% {other:7.2f}% {sram:8.2f}% {reg:7.2f}% "
            f"{weight_update:7.2f}% {input_update:7.2f}% "
            f"{skip_rate:9.3%} {layer.tops_per_w:8.4f}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate per-layer FFN energy report.")
    parser.add_argument("--model", choices=sorted(OPT_CONFIGS), default="opt-350m")
    parser.add_argument("--mode", choices=["prefill", "decode", "both"], default="both")
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--generated-tokens", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--skip-csv", type=Path, default=None)

    parser.add_argument("--sram-rw-fj-per-bit", type=float, default=30.9425)
    parser.add_argument("--tile-reg-write-fj-per-bit", type=float, default=3.587)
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
    layers = estimate(args)
    print_report(layers)
    write_outputs(layers, args)
    if args.csv:
        print()
        print(f"Wrote CSV: {args.csv}")
    if args.json:
        print(f"Wrote JSON: {args.json}")


if __name__ == "__main__":
    main()
