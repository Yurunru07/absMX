#!/usr/bin/env python3
"""OPT-350M / WikiText-2 预算规则（累计误差有界准入）跳过率扫描。

与 opt350m_wikitext2_skip_sweep.py 的固定阈值不同，本脚本实现论文
式 (4)(5) 的贪心预算规则：对每个 (token, 输出通道, 32块组)，按指数差
从大到小拒绝数据块，直至累计权重 sum(2^-shift) 超出预算 epsilon。

对每个 epsilon = 2^-q（默认 q = 8,7,6,5,4）输出：
  1. 逻辑块拒绝率（fc1 / fc2 / FFN 总体）；
  2. 实测累计误差 U 的均值与最大值（论文“界 vs 实测”面板的数据源）；
  3. 统一仿真器可直接使用的策略轨迹 CSV。

主导块（shift=0，权重 1 > epsilon）永不会被拒绝；全零激活块（指数
-128）权重下溢为 0，被免费拒绝——与论文 3.2.2 的性质一致。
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
    parser.add_argument(
        "--epsilon-exponents", type=int, nargs="+", default=[8, 7, 6, 5, 4],
        help="预算取 2^-q；默认扫描 q=8..4",
    )
    parser.add_argument("--output-channel-chunk", type=int, default=512)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument(
        "--dtype", choices=["float32", "float16", "bfloat16"], default="float32"
    )
    return parser.parse_args()


def choose_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("请求了 CUDA，但当前环境没有可用 CUDA 设备")
    return device


def block_exponents(values: torch.Tensor, block_size: int) -> torch.Tensor:
    values = values.detach().reshape(-1, values.shape[-1]).float()
    usable = values.shape[1] // block_size * block_size
    values = values[:, :usable].reshape(values.shape[0], usable // block_size, block_size)
    maximum = values.abs().amax(dim=-1)
    exponents = torch.full(
        maximum.shape, -128, device=maximum.device, dtype=torch.int16
    )
    nonzero = maximum > 0
    exponents[nonzero] = torch.floor(torch.log2(maximum[nonzero])).to(torch.int16)
    return exponents


def empty_stats(exponents: list[int]) -> dict[str, dict[str, Any]]:
    def one() -> dict[str, Any]:
        return {
            "total_blocks": 0,
            "total_groups": 0,
            "rejected": defaultdict(int),
            "u_sum": defaultdict(float),
            "u_max": defaultdict(float),
        }

    return {"fc1": one(), "fc2": one()}


def merge_stats(target: dict[str, Any], source: dict[str, Any], exps: list[int]) -> None:
    target["total_blocks"] += source["total_blocks"]
    target["total_groups"] += source["total_groups"]
    for q in exps:
        target["rejected"][q] += source["rejected"][q]
        target["u_sum"][q] += source["u_sum"][q]
        target["u_max"][q] = max(target["u_max"][q], source["u_max"][q])


def main() -> None:
    args = parse_args()
    exps = sorted(set(int(q) for q in args.epsilon_exponents), reverse=True)
    device = choose_device(args.device)
    dtype = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[args.dtype]
    args.output_dir.mkdir(parents=True, exist_ok=True)

    dataset = load_dataset(
        "wikitext", "wikitext-2-raw-v1", split="test", cache_dir=str(args.dataset_cache)
    )
    corpus = "\n\n".join(row["text"] for row in dataset if row["text"].strip())
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    token_ids = tokenizer(corpus, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
    usable = args.window_length - 1
    starts = np.linspace(0, len(token_ids) - usable, args.windows, dtype=np.int64).tolist()

    model = OPTForCausalLM.from_pretrained(
        args.model_dir, local_files_only=True, torch_dtype=dtype, low_cpu_mem_usage=True
    ).to(device).eval()

    current = empty_stats(exps)
    aggregate = empty_stats(exps)
    weight_cache: dict[str, torch.Tensor] = {}
    hooks = []

    def make_hook(module_name: str, kind: str):
        def hook(module: torch.nn.Module, inputs: tuple[torch.Tensor, ...], output: Any) -> None:
            act_exp = block_exponents(inputs[0], args.block_size)
            if module_name not in weight_cache:
                weight_cache[module_name] = block_exponents(module.weight, args.block_size)
            w_exp = weight_cache[module_name]
            stats = current[kind]
            for k0 in range(0, act_exp.shape[1], args.group_size_blocks):
                k1 = min(k0 + args.group_size_blocks, act_exp.shape[1])
                for o0 in range(0, w_exp.shape[0], args.output_channel_chunk):
                    o1 = min(o0 + args.output_channel_chunk, w_exp.shape[0])
                    prod = act_exp[:, None, k0:k1] + w_exp[None, o0:o1, k0:k1]
                    shift = prod.amax(dim=2, keepdim=True) - prod
                    weight = torch.pow(2.0, -shift.float())
                    sorted_weight, _ = torch.sort(weight, dim=2)
                    cumulative = torch.cumsum(sorted_weight, dim=2)
                    stats["total_blocks"] += int(shift.numel())
                    stats["total_groups"] += int(shift.shape[0] * shift.shape[1])
                    for q in exps:
                        eps = 2.0 ** (-q)
                        reject = cumulative <= eps
                        stats["rejected"][q] += int(reject.sum().item())
                        realized = (cumulative * reject).amax(dim=2)
                        stats["u_sum"][q] += float(realized.sum().item())
                        stats["u_max"][q] = max(
                            stats["u_max"][q], float(realized.max().item())
                        )

        return hook

    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear) and (name.endswith("fc1") or name.endswith("fc2")):
            hooks.append(module.register_forward_hook(make_hook(name, "fc1" if name.endswith("fc1") else "fc2")))

    decoded_windows: list[str] = []
    bos = tokenizer.bos_token_id
    for window_index, start in enumerate(starts):
        sequence = torch.empty(args.window_length, dtype=torch.long)
        sequence[0] = bos
        sequence[1:] = token_ids[start : start + usable]
        decoded_windows.append(tokenizer.decode(sequence[1:], skip_special_tokens=False))
        current = empty_stats(exps)
        with torch.inference_mode():
            model(
                input_ids=sequence.unsqueeze(0).to(device),
                attention_mask=torch.ones(1, args.window_length, device=device, dtype=torch.long),
            )
        for kind in ("fc1", "fc2"):
            merge_stats(aggregate[kind], current[kind], exps)
        done = {q: (aggregate["fc1"]["rejected"][q] + aggregate["fc2"]["rejected"][q]) for q in exps}
        total = aggregate["fc1"]["total_blocks"] + aggregate["fc2"]["total_blocks"]
        print(
            f"window={window_index} start={start} "
            + " ".join(f"eps=2^-{q}:{done[q]/total:.6%}" for q in exps),
            flush=True,
        )

    for hook in hooks:
        hook.remove()

    summary_rows: list[dict[str, Any]] = []
    for q in exps:
        row: dict[str, Any] = {"epsilon_exp": q, "epsilon": 2.0 ** (-q)}
        total_all = 0
        rejected_all = 0
        for kind in ("fc1", "fc2"):
            stats = aggregate[kind]
            total = stats["total_blocks"]
            rejected = stats["rejected"][q]
            groups = stats["total_groups"]
            row[f"{kind}_reject_fraction"] = rejected / total if total else 0.0
            row[f"{kind}_realized_u_mean"] = stats["u_sum"][q] / groups if groups else 0.0
            row[f"{kind}_realized_u_max"] = stats["u_max"][q]
            total_all += total
            rejected_all += rejected
        row["overall_reject_fraction"] = rejected_all / total_all if total_all else 0.0
        summary_rows.append(row)

    csv_path = args.output_dir / "opt350m_wikitext2_group32_budget_sweep.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    for q in exps:
        row = next(r for r in summary_rows if r["epsilon_exp"] == q)
        trace_path = args.output_dir / f"opt350m_wikitext2_group32_budget_2m{q}_trace.csv"
        with trace_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=["phase", "workload_pattern", "precision_bits", "digit_bits", "fraction", "provenance"],
            )
            writer.writeheader()
            for kind in ("fc1", "fc2"):
                frac = float(row[f"{kind}_reject_fraction"])
                provenance = (
                    "OPT-350M WikiText-2 test, 8x1024 tokens, FP32, budget rule "
                    f"epsilon=2^-{q}, greedy cumulative-error admission"
                )
                writer.writerow({
                    "phase": "*", "workload_pattern": kind,
                    "precision_bits": 0, "digit_bits": 4,
                    "fraction": f"{frac:.12f}", "provenance": provenance,
                })
                writer.writerow({
                    "phase": "*", "workload_pattern": kind,
                    "precision_bits": 8, "digit_bits": 4,
                    "fraction": f"{1.0 - frac:.12f}",
                    "provenance": "derived complement of budget reject fraction",
                })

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

    json_path = args.output_dir / "opt350m_wikitext2_group32_budget_sweep.json"
    json_path.write_text(
        json.dumps(
            {
                "model_dir": str(args.model_dir.resolve()),
                "dataset": "wikitext/wikitext-2-raw-v1:test",
                "rule": "budget (greedy cumulative-error admission, paper Eq. 4/5)",
                "device": str(device),
                "dtype": str(dtype),
                "windows": args.windows,
                "window_length": args.window_length,
                "block_size": args.block_size,
                "group_size_blocks": args.group_size_blocks,
                "epsilon_exponents": exps,
                "guarantee_note": (
                    "realized_u_max must stay <= epsilon for every row; this is "
                    "the empirical bound-vs-realized evidence for the paper"
                ),
                "summary": summary_rows,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"wrote {csv_path}")
    print(f"wrote {json_path}")
    print(f"wrote per-epsilon traces under {args.output_dir}")


if __name__ == "__main__":
    main()
