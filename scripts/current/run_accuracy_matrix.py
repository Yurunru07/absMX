#!/usr/bin/env python3
"""批量运行论文表 II 的精度矩阵：模型 × 数据集 × 误差消融。

六个消融档（与论文表格一一对应）：
  ideal_bf16       理想 BF16（无量化，作为参考）
  ideal_mxint8     仅 MXINT8 格式量化
  efac_only        MXINT8 + EFAC 准入误差
  sc_only          MXINT8 + 随机计算误差
  macro_only       MXINT8 + CIM 宏误差（ADC + MBS）
  all_errors       全部误差叠加

用法（在审查包根目录，PYTHONPATH 指向 simulator）：
  python scripts/current/run_accuracy_matrix.py \
      --model-root /data/models \
      --wikitext /data/wikitext2_texts.json \
      --lambada  /data/lambada_texts.json \
      --models opt-125m opt-350m opt-1.3b qwen3-4b qwen3-8b qwen3-32b

模型目录约定：<model-root>/<model-name>，例如 /data/models/opt-350m。
可用 --model-path NAME=PATH 覆盖个别模型的路径。
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import traceback
from pathlib import Path
from typing import Any, Dict, List

BUNDLE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BUNDLE_ROOT / "simulator"))

from absmx_simulator.config import DEFAULT_CONFIG, validate_config  # noqa: E402
from absmx_simulator.datapaths import apply_preset  # noqa: E402
from absmx_simulator.accuracy import run_accuracy  # noqa: E402

import copy  # noqa: E402

# (tag, adc_numeric_model, transfer_model, mbs, sc, policy_mode, admission_rule,
#  quantize_weights, run_baseline)
ABLATIONS = [
    ("ideal_bf16", "format_only", "ideal", False, False, "default_precision", "threshold", False, True),
    ("ideal_mxint8", "format_only", "ideal", False, False, "default_precision", "threshold", True, False),
    ("efac_only", "per_digit_fixed6", "ideal", False, False, "importance_rules", "budget", True, False),
    ("sc_only", "per_digit_fixed6", "ideal", False, True, "default_precision", "threshold", True, False),
    ("macro_only", "per_digit_fixed6", "paper_sndr_surrogate", True, False, "default_precision", "threshold", True, False),
    ("all_errors", "per_digit_fixed6", "paper_sndr_surrogate", True, True, "importance_rules", "budget", True, False),
]

DEFAULT_MODELS = [
    "opt-125m", "opt-350m", "opt-1.3b", "qwen3-4b", "qwen3-8b", "qwen3-32b",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-root", type=Path, required=True,
                        help="模型快照根目录；每个模型位于 <root>/<model-name>")
    parser.add_argument("--model-path", action="append", default=[],
                        help="覆盖个别模型路径，格式 NAME=PATH（可重复）")
    parser.add_argument("--wikitext", type=Path, required=True,
                        help="WikiText-2 文本 JSON（texts 列表）")
    parser.add_argument("--lambada", type=Path, required=True,
                        help="LAMBADA 文本 JSON（texts 列表）")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--ablations", nargs="+",
                        default=[a[0] for a in ABLATIONS])
    parser.add_argument("--context-length", type=int, default=1024)
    parser.add_argument("--max-samples", type=int, default=8)
    parser.add_argument("--error-budget", type=float, default=2.0 ** -6)
    parser.add_argument("--vector-chunk", type=int, default=64)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", default="float32")
    parser.add_argument("--output-dir", type=Path,
                        default=BUNDLE_ROOT / "results" / "accuracy_matrix")
    parser.add_argument("--continue-on-error", action="store_true",
                        help="单个组合失败时继续跑其余组合")
    return parser.parse_args()


def resolve_model_dirs(args: argparse.Namespace) -> Dict[str, Path]:
    overrides: Dict[str, Path] = {}
    for entry in args.model_path:
        if "=" not in entry:
            raise ValueError(f"--model-path 需要 NAME=PATH，收到 {entry!r}")
        name, path = entry.split("=", 1)
        overrides[name.strip().lower()] = Path(path.strip())
    return {
        model: overrides.get(model, args.model_root / model)
        for model in args.models
    }


def build_config(
    args: argparse.Namespace,
    model: str,
    text_file: Path,
    ablation: tuple,
    model_dir: Path,
) -> Dict[str, Any]:
    (tag, adc_model, transfer, mbs, sc, policy_mode,
     rule, quantize_weights, run_baseline) = ablation

    config = copy.deepcopy(DEFAULT_CONFIG)
    config["meta"] = {
        "name": f"acc_{model}_{text_file.stem}_{tag}",
        "description": f"accuracy matrix leg {tag} on {model}",
    }
    config["workload"]["model"] = model
    config["workload"]["mode"] = "prefill"
    config["workload"]["scope"] = "ffn"
    config["workload"]["seq_len"] = args.context_length
    config["workload"]["context_len"] = args.context_length

    config["policy"]["trace_csv"] = None
    config["policy"]["admission_rule"] = rule
    config["policy"]["error_budget"] = args.error_budget

    config["fixed_adc_model"]["transfer_model"] = transfer
    config["fixed_adc_model"]["mbs_error_enabled"] = mbs
    config["fixed_adc_model"]["sc_stream_enabled"] = sc

    acc = config["accuracy"]
    acc["model_dir"] = str(model_dir)
    acc["text_file"] = str(text_file)
    acc["max_samples"] = args.max_samples
    acc["max_length"] = args.context_length
    acc["device"] = args.device
    acc["dtype"] = args.dtype
    acc["scope"] = "ffn"
    acc["policy_mode"] = policy_mode
    acc["adc_numeric_model"] = adc_model
    acc["quantize_weights"] = quantize_weights
    acc["weight_encoding"] = "e8m0"
    # Never stack the legacy probabilistic code-error model on top of the
    # SNDR surrogate; config validation rejects that combination.
    acc["inject_fixed_adc_error"] = False
    acc["weight_importance_reduction"] = "none"
    acc["run_baseline"] = run_baseline
    acc["vector_chunk"] = args.vector_chunk

    apply_preset(config, "absmx")
    validate_config(config)
    return config


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model_dirs = resolve_model_dirs(args)
    selected = [a for a in ABLATIONS if a[0] in set(args.ablations)]
    datasets = {"wikitext2": args.wikitext, "lambada": args.lambada}

    rows: List[Dict[str, Any]] = []
    for model in args.models:
        model_dir = model_dirs[model]
        if not model_dir.exists():
            print(f"[skip] 模型目录不存在: {model_dir}", flush=True)
            continue
        for ds_name, text_file in datasets.items():
            for ablation in selected:
                tag = ablation[0]
                label = f"{model}/{ds_name}/{tag}"
                try:
                    config = build_config(args, model, text_file, ablation, model_dir)
                    result = run_accuracy(config)
                except Exception as exc:  # noqa: BLE001
                    print(f"[fail] {label}: {exc}", flush=True)
                    if not args.continue_on_error:
                        traceback.print_exc()
                        raise
                    rows.append({
                        "model": model, "dataset": ds_name, "ablation": tag,
                        "perplexity": "", "baseline_perplexity": "",
                        "relative_delta": "", "error": str(exc),
                    })
                    continue

                scheduled = result["scheduled_mxint8"]
                baseline = result.get("baseline") or {}
                row = {
                    "model": model,
                    "dataset": ds_name,
                    "ablation": tag,
                    "perplexity": scheduled["perplexity"],
                    "baseline_perplexity": baseline.get("perplexity", ""),
                    "relative_delta": result.get("comparison", {}).get(
                        "relative_perplexity_delta", ""
                    ),
                    "tokens": scheduled["prediction_tokens"],
                    "error": "",
                }
                rows.append(row)

                out = args.output_dir / model / ds_name
                out.mkdir(parents=True, exist_ok=True)
                (out / f"{tag}.json").write_text(
                    json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
                )
                print(
                    f"[ok] {label}: PPL={scheduled['perplexity']:.4f}",
                    flush=True,
                )

                # Write the aggregate after every leg so a long run is resumable.
                summary = args.output_dir / "accuracy_matrix.csv"
                with summary.open("w", encoding="utf-8", newline="") as handle:
                    writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
                    writer.writeheader()
                    writer.writerows(rows)

    print(f"wrote {args.output_dir / 'accuracy_matrix.csv'}")


if __name__ == "__main__":
    main()
