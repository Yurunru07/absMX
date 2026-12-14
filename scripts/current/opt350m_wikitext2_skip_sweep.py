#!/usr/bin/env python3
"""统计 OPT-350M 在 WikiText-2 输入下的 absMX 指数差跳过率。

统计单位是“一个输出通道上的一个 32 元素 MX 乘积块”。对于一次
K=1024 的芯片计算，默认在 32 个连续 MX 块中先求乘积指数最大值：

    product_exp[i] = activation_exp[i] + weight_exp[i]
    shift[i] = max(product_exp) - product_exp[i]

当 shift > threshold 时，该逻辑块被判为 skip。默认扫描 threshold=4..8，
并输出 threshold=6 的统一仿真器策略轨迹。

注意：逻辑块跳过率不一定等于整个 32x16 CIM 宏的物理关闭率。若宏只能
整体关闭，需要进一步要求同一宏的 16 个输出列全部满足跳过条件。
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, OPTForCausalLM


REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MODEL_DIR = (
    REPO_ROOT
    / "py"
    / "MACRO26_models"
    / "models--facebook--opt-350m"
    / "snapshots"
    / "08ab08cc4b72ff5593870b5d527cf4230323703c"
)
DEFAULT_DATASET_CACHE = REPO_ROOT / "py" / ".cache" / "huggingface" / "datasets"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parents[2] / "traces"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--dataset-cache", type=Path, default=DEFAULT_DATASET_CACHE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--windows", type=int, default=8)
    parser.add_argument("--window-length", type=int, default=1024)
    parser.add_argument("--block-size", type=int, default=32)
    parser.add_argument("--group-size-blocks", type=int, default=32)
    parser.add_argument("--thresholds", type=int, nargs="+", default=[4, 5, 6, 7, 8])
    parser.add_argument("--trace-threshold", type=int, default=6)
    parser.add_argument("--output-channel-chunk", type=int, default=512)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument(
        "--dtype",
        choices=["float32", "float16", "bfloat16"],
        default="float32",
    )
    return parser.parse_args()


def choose_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("请求了 CUDA，但当前环境没有可用 CUDA 设备")
    return device


def choose_dtype(name: str, device: torch.device) -> torch.dtype:
    mapping = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    dtype = mapping[name]
    if device.type == "cpu" and dtype == torch.float16:
        raise ValueError("CPU 前向不建议使用 float16，请改用 float32 或 bfloat16")
    return dtype


def empty_stats() -> dict[str, dict[str, Any]]:
    return {
        "fc1": {"total": 0, "skipped": defaultdict(int)},
        "fc2": {"total": 0, "skipped": defaultdict(int)},
    }


def block_exponents(values: torch.Tensor, block_size: int) -> torch.Tensor:
    values = values.detach().reshape(-1, values.shape[-1]).float()
    usable = values.shape[1] // block_size * block_size
    values = values[:, :usable].reshape(values.shape[0], usable // block_size, block_size)
    maximum = values.abs().amax(dim=-1)
    exponents = torch.full(
        maximum.shape,
        -128,
        device=maximum.device,
        dtype=torch.int16,
    )
    nonzero = maximum > 0
    exponents[nonzero] = torch.floor(torch.log2(maximum[nonzero])).to(torch.int16)
    return exponents


def add_stats(target: dict[str, Any], source: dict[str, Any], thresholds: list[int]) -> None:
    target["total"] += int(source["total"])
    for threshold in thresholds:
        target["skipped"][threshold] += int(source["skipped"][threshold])


def main() -> None:
    args = parse_args()
    thresholds = sorted(set(int(value) for value in args.thresholds))
    if args.trace_threshold not in thresholds:
        thresholds.append(int(args.trace_threshold))
        thresholds.sort()
    if args.group_size_blocks <= 0 or args.block_size <= 0:
        raise ValueError("block-size 和 group-size-blocks 必须为正整数")

    device = choose_device(args.device)
    dtype = choose_dtype(args.dtype, device)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    dataset = load_dataset(
        "wikitext",
        "wikitext-2-raw-v1",
        split="test",
        cache_dir=str(args.dataset_cache),
    )
    corpus = "\n\n".join(row["text"] for row in dataset if row["text"].strip())
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    token_ids = tokenizer(
        corpus,
        add_special_tokens=False,
        return_tensors="pt",
    )["input_ids"][0]
    usable_window_payload = args.window_length - 1
    if len(token_ids) < usable_window_payload:
        raise ValueError("WikiText-2 token 数少于指定窗口长度")
    starts = np.linspace(
        0,
        len(token_ids) - usable_window_payload,
        args.windows,
        dtype=np.int64,
    ).tolist()

    model = OPTForCausalLM.from_pretrained(
        args.model_dir,
        local_files_only=True,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
    ).to(device).eval()

    current = empty_stats()
    aggregate = empty_stats()
    weight_cache: dict[str, torch.Tensor] = {}
    hooks = []

    def make_hook(module_name: str, kind: str):
        def hook(module: torch.nn.Module, inputs: tuple[torch.Tensor, ...], output: Any) -> None:
            activation_exp = block_exponents(inputs[0], args.block_size)
            if module_name not in weight_cache:
                weight_cache[module_name] = block_exponents(module.weight, args.block_size)
            weight_exp = weight_cache[module_name]

            for k0 in range(0, activation_exp.shape[1], args.group_size_blocks):
                k1 = min(k0 + args.group_size_blocks, activation_exp.shape[1])
                for o0 in range(0, weight_exp.shape[0], args.output_channel_chunk):
                    o1 = min(o0 + args.output_channel_chunk, weight_exp.shape[0])
                    product_exp = (
                        activation_exp[:, None, k0:k1]
                        + weight_exp[None, o0:o1, k0:k1]
                    )
                    shift = product_exp.amax(dim=2, keepdim=True) - product_exp
                    current[kind]["total"] += int(shift.numel())
                    for threshold in thresholds:
                        current[kind]["skipped"][threshold] += int(
                            torch.count_nonzero(shift > threshold).item()
                        )

        return hook

    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear) and (
            name.endswith("fc1") or name.endswith("fc2")
        ):
            kind = "fc1" if name.endswith("fc1") else "fc2"
            hooks.append(module.register_forward_hook(make_hook(name, kind)))

    per_window: list[dict[str, Any]] = []
    decoded_windows: list[str] = []
    bos_token_id = tokenizer.bos_token_id
    if bos_token_id is None:
        raise ValueError("OPT tokenizer 缺少 bos_token_id")

    for window_index, start in enumerate(starts):
        sequence = torch.empty(args.window_length, dtype=torch.long)
        sequence[0] = bos_token_id
        sequence[1:] = token_ids[start : start + usable_window_payload]
        decoded_windows.append(tokenizer.decode(sequence[1:], skip_special_tokens=False))
        current = empty_stats()
        with torch.inference_mode():
            model(
                input_ids=sequence.unsqueeze(0).to(device),
                attention_mask=torch.ones(
                    1,
                    args.window_length,
                    device=device,
                    dtype=torch.long,
                ),
            )

        total = sum(int(current[kind]["total"]) for kind in ("fc1", "fc2"))
        row: dict[str, Any] = {
            "window": window_index,
            "start_token": int(start),
            "total_blocks": total,
        }
        for threshold in thresholds:
            skipped = sum(
                int(current[kind]["skipped"][threshold]) for kind in ("fc1", "fc2")
            )
            row[f"skip_rate_2m{threshold}"] = skipped / total if total else 0.0
        per_window.append(row)
        for kind in ("fc1", "fc2"):
            add_stats(aggregate[kind], current[kind], thresholds)
        rates = " ".join(
            f"2^-{threshold}={row[f'skip_rate_2m{threshold}']:.6%}"
            for threshold in thresholds
        )
        print(f"window={window_index} start={start} {rates}", flush=True)

    for hook in hooks:
        hook.remove()

    summary_rows: list[dict[str, Any]] = []
    overall_total = sum(int(aggregate[kind]["total"]) for kind in ("fc1", "fc2"))
    for threshold in thresholds:
        fc1_total = int(aggregate["fc1"]["total"])
        fc2_total = int(aggregate["fc2"]["total"])
        fc1_skipped = int(aggregate["fc1"]["skipped"][threshold])
        fc2_skipped = int(aggregate["fc2"]["skipped"][threshold])
        overall_skipped = fc1_skipped + fc2_skipped
        window_rates = np.asarray(
            [row[f"skip_rate_2m{threshold}"] for row in per_window],
            dtype=np.float64,
        )
        summary_rows.append(
            {
                "retained_range": f"2^-{threshold}",
                "skip_rule": f"shift > {threshold}",
                "threshold": threshold,
                "fc1_total_blocks": fc1_total,
                "fc1_skipped_blocks": fc1_skipped,
                "fc1_skip_fraction": fc1_skipped / fc1_total if fc1_total else 0.0,
                "fc2_total_blocks": fc2_total,
                "fc2_skipped_blocks": fc2_skipped,
                "fc2_skip_fraction": fc2_skipped / fc2_total if fc2_total else 0.0,
                "overall_total_blocks": overall_total,
                "overall_skipped_blocks": overall_skipped,
                "overall_skip_fraction": overall_skipped / overall_total if overall_total else 0.0,
                "window_sample_std": float(window_rates.std(ddof=1)) if len(window_rates) > 1 else 0.0,
                "window_min": float(window_rates.min()),
                "window_max": float(window_rates.max()),
            }
        )

    csv_path = args.output_dir / "opt350m_wikitext2_group32_skip_sweep.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    selected = next(
        row for row in summary_rows if int(row["threshold"]) == int(args.trace_threshold)
    )
    trace_path = args.output_dir / "opt350m_wikitext2_group32_range2m6_trace.csv"
    with trace_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "phase",
                "workload_pattern",
                "precision_bits",
                "digit_bits",
                "fraction",
                "provenance",
            ],
        )
        writer.writeheader()
        for kind in ("fc1", "fc2"):
            skip_fraction = float(selected[f"{kind}_skip_fraction"])
            provenance = (
                "OPT-350M WikiText-2 test, 8x1024 tokens, FP32, "
                "32 MX blocks per controller group, skip when shift>6; "
                "logical per-output-channel block fraction"
            )
            writer.writerow(
                {
                    "phase": "*",
                    "workload_pattern": kind,
                    "precision_bits": 0,
                    "digit_bits": 4,
                    "fraction": f"{skip_fraction:.12f}",
                    "provenance": provenance,
                }
            )
            writer.writerow(
                {
                    "phase": "*",
                    "workload_pattern": kind,
                    "precision_bits": 8,
                    "digit_bits": 4,
                    "fraction": f"{1.0 - skip_fraction:.12f}",
                    "provenance": "derived complement of logical skip fraction",
                }
            )

    text_path = args.output_dir / "wikitext2_uniform_8x1024_texts.json"
    text_path.write_text(
        json.dumps(
            {
                "dataset": "wikitext/wikitext-2-raw-v1:test",
                "token_starts": starts,
                "window_length_with_bos": args.window_length,
                "texts": decoded_windows,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    json_path = args.output_dir / "opt350m_wikitext2_group32_skip_sweep.json"
    json_path.write_text(
        json.dumps(
            {
                "model_dir": str(args.model_dir.resolve()),
                "dataset": "wikitext/wikitext-2-raw-v1:test",
                "dataset_rows": len(dataset),
                "dataset_tokens_without_bos": len(token_ids),
                "device": str(device),
                "dtype": str(dtype),
                "windows": args.windows,
                "window_length": args.window_length,
                "window_starts": starts,
                "block_size": args.block_size,
                "group_size_blocks": args.group_size_blocks,
                "skip_unit": "per-output-channel 32-element product block",
                "macro_mapping_warning": (
                    "This logical block fraction is not automatically the physical 32x16 "
                    "macro-off fraction. Whole-macro gating requires all affected columns "
                    "to satisfy the skip condition or independent column/bank gating."
                ),
                "summary": summary_rows,
                "per_window": per_window,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"wrote {csv_path}")
    print(f"wrote {json_path}")
    print(f"wrote {trace_path}")
    print(f"wrote {text_path}")


if __name__ == "__main__":
    main()
