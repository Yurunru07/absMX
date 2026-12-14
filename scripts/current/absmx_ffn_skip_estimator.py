#!/usr/bin/env python3
"""Estimate absMX FFN block skipping for OPT weights.

This estimates the hardware skip rule used inside one accumulation group:

1. Split the K dimension into 32-element MX blocks.
2. For a tile K chunk of 256 elements, eight 32-element blocks are accumulated.
3. Compute the shared exponent of each block from the block maximum.
4. Find the maximum exponent among the eight blocks.
5. Skip blocks with (max_exp - block_exp) > shift_threshold.

The default threshold is 6, matching the absMX retained output-width rule.
This script estimates skip from weight exponents only. If activation block
exponents are available, product-block exponents should be estimated as
activation_exp + weight_exp.
"""

from __future__ import annotations

import argparse
import csv
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np
from safetensors import safe_open


DEFAULT_OPT350M_SAFETENSORS = (
    Path(__file__).resolve().parent
    / "MACRO26_models"
    / "models--facebook--opt-350m"
    / "snapshots"
    / "dc18cb1d9753e32a3ca31571c6177b4a460f75b9"
    / "model.safetensors"
)


@dataclass
class LayerSkipStats:
    name: str
    shape: str
    layer_type: str
    total_groups: int
    total_blocks: int
    skipped_blocks: int
    skip_rate: float


def block_exponents(matrix: np.ndarray, block_size: int) -> np.ndarray:
    """Return floor(log2(max(abs(block)))) for K-axis MX blocks.

    matrix shape follows PyTorch Linear weight layout: [out_features, in_features].
    Blocks are taken along the input/K dimension for every output channel.
    """

    out_features, in_features = matrix.shape
    if in_features % block_size != 0:
        usable_k = (in_features // block_size) * block_size
        matrix = matrix[:, :usable_k]
        in_features = usable_k

    reshaped = matrix.reshape(out_features, in_features // block_size, block_size)
    max_abs = np.max(np.abs(reshaped), axis=2)
    exponents = np.full(max_abs.shape, -128.0, dtype=np.float32)
    nonzero = max_abs > 0
    exponents[nonzero] = np.floor(np.log2(max_abs[nonzero]))
    return exponents


def analyze_weight(
    name: str,
    matrix: np.ndarray,
    block_size: int,
    tile_k: int,
    resident_n: int,
    shift_threshold: int,
) -> LayerSkipStats:
    exps = block_exponents(matrix, block_size)
    out_features, k_blocks = exps.shape
    blocks_per_group = tile_k // block_size
    if blocks_per_group <= 0:
        raise ValueError("tile_k must be at least one block_size")

    skipped = 0
    total_blocks = 0
    total_groups = 0

    for n0 in range(0, out_features, resident_n):
        n1 = min(n0 + resident_n, out_features)
        exp_n = exps[n0:n1, :]
        for kb0 in range(0, k_blocks, blocks_per_group):
            kb1 = min(kb0 + blocks_per_group, k_blocks)
            group = exp_n[:, kb0:kb1]
            max_exp = np.max(group, axis=1, keepdims=True)
            skipped += int(np.sum((max_exp - group) > shift_threshold))
            total_blocks += group.size
            total_groups += group.shape[0]

    layer_type = "fc1" if ".fc1." in name else "fc2" if ".fc2." in name else "other"
    return LayerSkipStats(
        name=name,
        shape=f"{matrix.shape[0]}x{matrix.shape[1]}",
        layer_type=layer_type,
        total_groups=total_groups,
        total_blocks=total_blocks,
        skipped_blocks=skipped,
        skip_rate=(skipped / total_blocks) if total_blocks else 0.0,
    )


def ffn_weight_names(path: Path) -> List[str]:
    names: List[str] = []
    with safe_open(str(path), framework="np") as f:
        for key in f.keys():
            if key.endswith(".weight") and (".fc1." in key or ".fc2." in key):
                names.append(key)
    return sorted(names)


def analyze(path: Path, block_size: int, tile_k: int, resident_n: int, shift_threshold: int) -> List[LayerSkipStats]:
    rows: List[LayerSkipStats] = []
    names = ffn_weight_names(path)
    with safe_open(str(path), framework="np") as f:
        for name in names:
            weight = f.get_tensor(name).astype(np.float32, copy=False)
            rows.append(analyze_weight(name, weight, block_size, tile_k, resident_n, shift_threshold))
    return rows


def summarize(rows: Iterable[LayerSkipStats]) -> Dict[str, float]:
    rows = list(rows)
    total_blocks = sum(r.total_blocks for r in rows)
    skipped_blocks = sum(r.skipped_blocks for r in rows)
    fc1 = [r for r in rows if r.layer_type == "fc1"]
    fc2 = [r for r in rows if r.layer_type == "fc2"]

    def rate(subset: List[LayerSkipStats]) -> float:
        total = sum(r.total_blocks for r in subset)
        skipped = sum(r.skipped_blocks for r in subset)
        return skipped / total if total else 0.0

    return {
        "layers": len(rows),
        "total_blocks": total_blocks,
        "skipped_blocks": skipped_blocks,
        "skip_rate": skipped_blocks / total_blocks if total_blocks else 0.0,
        "fc1_skip_rate": rate(fc1),
        "fc2_skip_rate": rate(fc2),
        "min_layer_skip_rate": min((r.skip_rate for r in rows), default=0.0),
        "max_layer_skip_rate": max((r.skip_rate for r in rows), default=0.0),
        "mean_layer_skip_rate": float(np.mean([r.skip_rate for r in rows])) if rows else 0.0,
    }


def write_csv(path: Path, rows: List[LayerSkipStats]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(asdict(rows[0]).keys()) if rows else [])
        if rows:
            writer.writeheader()
            for row in rows:
                writer.writerow(asdict(row))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Estimate FFN MX block skip rate for absMX.")
    parser.add_argument("--weights", type=Path, default=DEFAULT_OPT350M_SAFETENSORS)
    parser.add_argument("--block-size", type=int, default=32)
    parser.add_argument("--tile-k", type=int, default=256)
    parser.add_argument("--resident-n", type=int, default=64)
    parser.add_argument("--shift-threshold", type=int, default=6)
    parser.add_argument("--csv", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = analyze(args.weights, args.block_size, args.tile_k, args.resident_n, args.shift_threshold)
    summary = summarize(rows)

    print("absMX FFN skip estimator")
    print("=" * 72)
    print(f"Weights:         {args.weights}")
    print(f"FFN layers:      {summary['layers']}")
    print(f"Block size:      {args.block_size}")
    print(f"Tile K:          {args.tile_k}")
    print(f"Resident N:      {args.resident_n}")
    print(f"Skip rule:       max_exp - block_exp > {args.shift_threshold}")
    print()
    print(f"Total blocks:    {summary['total_blocks']:,}")
    print(f"Skipped blocks:  {summary['skipped_blocks']:,}")
    print(f"Skip rate:       {summary['skip_rate']:.6%}")
    print(f"FC1 skip rate:   {summary['fc1_skip_rate']:.6%}")
    print(f"FC2 skip rate:   {summary['fc2_skip_rate']:.6%}")
    print(f"Layer min/max:   {summary['min_layer_skip_rate']:.6%} / {summary['max_layer_skip_rate']:.6%}")
    print(f"Layer mean:      {summary['mean_layer_skip_rate']:.6%}")

    print()
    print("Top skipped layers")
    print("-" * 72)
    for row in sorted(rows, key=lambda r: r.skip_rate, reverse=True)[:10]:
        print(f"{row.name:62s} {row.skip_rate:.6%} skipped={row.skipped_blocks:,}")

    if args.csv:
        write_csv(args.csv, rows)
        print()
        print(f"Wrote CSV: {args.csv}")


if __name__ == "__main__":
    main()
