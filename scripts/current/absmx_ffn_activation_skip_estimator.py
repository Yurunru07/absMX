#!/usr/bin/env python3
"""Activation-aware absMX FFN skip estimate for OPT-350M.

This script runs a short local forward pass, captures FFN fc1/fc2 input
activations, and estimates skip rate from product-block exponents:

    product_exp = activation_block_exp + weight_block_exp

The skip rule is:

    skip if max(product_exp within 8 K-block accumulation group) - product_exp > 6

This is still an estimate: it samples a limited number of token positions.
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from transformers import AutoTokenizer, OPTForCausalLM


DEFAULT_MODEL_DIR = (
    Path(__file__).resolve().parent
    / "MACRO26_models"
    / "models--facebook--opt-350m"
    / "snapshots"
    / "08ab08cc4b72ff5593870b5d527cf4230323703c"
)
DEFAULT_SAMPLE_JSON = Path(__file__).resolve().parent / "c4_local_samples.json"


@dataclass
class SkipCount:
    total_blocks: int = 0
    skipped_blocks: int = 0

    @property
    def rate(self) -> float:
        return self.skipped_blocks / self.total_blocks if self.total_blocks else 0.0

    def add(self, other: "SkipCount") -> None:
        self.total_blocks += other.total_blocks
        self.skipped_blocks += other.skipped_blocks


def block_exp_from_vectors(vectors: np.ndarray, block_size: int) -> np.ndarray:
    """vectors: [tokens, K] -> [tokens, K/block_size]."""
    tokens, k = vectors.shape
    usable_k = (k // block_size) * block_size
    vectors = vectors[:, :usable_k]
    reshaped = vectors.reshape(tokens, usable_k // block_size, block_size)
    max_abs = np.max(np.abs(reshaped), axis=2)
    out = np.full(max_abs.shape, -128.0, dtype=np.float32)
    nonzero = max_abs > 0
    out[nonzero] = np.floor(np.log2(max_abs[nonzero]))
    return out


def block_exp_from_weight(weight: np.ndarray, block_size: int) -> np.ndarray:
    """weight: [out_features, K] -> [out_features, K/block_size]."""
    out_features, k = weight.shape
    usable_k = (k // block_size) * block_size
    weight = weight[:, :usable_k]
    reshaped = weight.reshape(out_features, usable_k // block_size, block_size)
    max_abs = np.max(np.abs(reshaped), axis=2)
    out = np.full(max_abs.shape, -128.0, dtype=np.float32)
    nonzero = max_abs > 0
    out[nonzero] = np.floor(np.log2(max_abs[nonzero]))
    return out


def estimate_product_skip(
    activation: np.ndarray,
    weight: np.ndarray,
    block_size: int,
    tile_k: int,
    resident_n: int,
    threshold: int,
) -> SkipCount:
    act_exp = block_exp_from_vectors(activation, block_size)
    weight_exp = block_exp_from_weight(weight, block_size)
    tokens, k_blocks = act_exp.shape
    out_features = weight_exp.shape[0]
    blocks_per_group = tile_k // block_size

    result = SkipCount()
    for n0 in range(0, out_features, resident_n):
        n1 = min(n0 + resident_n, out_features)
        w_n = weight_exp[n0:n1, :]
        for kb0 in range(0, k_blocks, blocks_per_group):
            kb1 = min(kb0 + blocks_per_group, k_blocks)
            prod = act_exp[:, None, kb0:kb1] + w_n[None, :, kb0:kb1]
            max_exp = np.max(prod, axis=2, keepdims=True)
            result.skipped_blocks += int(np.sum((max_exp - prod) > threshold))
            result.total_blocks += int(prod.size)
    return result


def load_texts(path: Path, max_samples: int) -> List[str]:
    if not path.exists():
        return ["The quick brown fox jumps over the lazy dog. " * 64]
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return [str(x) for x in data[:max_samples]]
    return [str(data)]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Estimate activation-aware FFN skip rate.")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--sample-json", type=Path, default=DEFAULT_SAMPLE_JSON)
    parser.add_argument("--max-samples", type=int, default=1)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--block-size", type=int, default=32)
    parser.add_argument("--tile-k", type=int, default=256)
    parser.add_argument("--resident-n", type=int, default=64)
    parser.add_argument("--shift-threshold", type=int, default=6)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--csv", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if args.device == "cuda" and torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    model = OPTForCausalLM.from_pretrained(args.model_dir, torch_dtype=torch.float32).to(device).eval()

    module_lookup = dict(model.named_modules())
    target_names = [
        name
        for name, module in module_lookup.items()
        if isinstance(module, torch.nn.Linear) and (name.endswith("fc1") or name.endswith("fc2"))
    ]

    counts: Dict[str, SkipCount] = {name: SkipCount() for name in target_names}

    hooks = []

    def make_hook(name: str):
        def hook(module, inputs, output):
            activation = inputs[0].detach().float().cpu().numpy().reshape(-1, module.in_features)
            weight = module.weight.detach().float().cpu().numpy()
            counts[name].add(
                estimate_product_skip(
                    activation,
                    weight,
                    args.block_size,
                    args.tile_k,
                    args.resident_n,
                    args.shift_threshold,
                )
            )

        return hook

    for name in target_names:
        hooks.append(module_lookup[name].register_forward_hook(make_hook(name)))

    texts = load_texts(args.sample_json, args.max_samples)
    with torch.no_grad():
        for text in texts:
            encoded = tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=args.max_length,
            ).to(device)
            model(**encoded)

    for hook in hooks:
        hook.remove()

    total = SkipCount()
    fc1 = SkipCount()
    fc2 = SkipCount()
    for name, count in counts.items():
        total.add(count)
        if name.endswith("fc1"):
            fc1.add(count)
        elif name.endswith("fc2"):
            fc2.add(count)

    print("Activation-aware FFN skip estimate")
    print("=" * 72)
    print(f"Model dir:       {args.model_dir}")
    print(f"Samples:         {len(texts)}")
    print(f"Max length:      {args.max_length}")
    print(f"Device:          {device}")
    print(f"Skip rule:       max(product_exp) - product_exp > {args.shift_threshold}")
    print()
    print(f"Total blocks:    {total.total_blocks:,}")
    print(f"Skipped blocks:  {total.skipped_blocks:,}")
    print(f"Skip rate:       {total.rate:.6%}")
    print(f"FC1 skip rate:   {fc1.rate:.6%}")
    print(f"FC2 skip rate:   {fc2.rate:.6%}")
    print()
    print("Top skipped layers")
    print("-" * 72)
    for name, count in sorted(counts.items(), key=lambda item: item[1].rate, reverse=True)[:10]:
        print(f"{name:54s} {count.rate:.6%} skipped={count.skipped_blocks:,}")

    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=["name", "layer", "linear", "total_blocks", "skipped_blocks", "skip_rate"],
            )
            writer.writeheader()
            for name, count in sorted(counts.items()):
                parts = name.split(".")
                layer = int(parts[3]) if len(parts) > 3 and parts[2] == "layers" else -1
                linear = parts[-1]
                writer.writerow(
                    {
                        "name": name,
                        "layer": layer,
                        "linear": linear,
                        "total_blocks": count.total_blocks,
                        "skipped_blocks": count.skipped_blocks,
                        "skip_rate": count.rate,
                    }
                )
        print()
        print(f"Wrote CSV: {args.csv}")


if __name__ == "__main__":
    main()
