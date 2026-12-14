#!/usr/bin/env python3
"""批量运行能效矩阵：数据通路基线 × 模型。

四个数据通路（见 simulator/absmx_simulator/datapaths.py）：
  absmx          本文方案（MBS + 混合 SC-ADC + HSAA + EFAC 准入）
  a-mx           全模拟 MX-CIM 基线（宏 90.365 pJ，无准入）
  b-mx           全数字二进制 MAC 基线（宏 196.8 pJ，2 clk/digit，无准入）
  cambricon-cim  编码基改造的模拟 CIM 基线（执行 MXINT8）

用法（在审查包根目录）：
  python scripts/current/run_energy_matrix.py \
      --trace traces/opt350m_wikitext2_group32_budget_2m6_trace.csv

--trace 只作用于 absMX（其余基线无准入机制）。若省略则 absMX 也按
无准入运行，此时可用于给出"关闭准入"的对照点。
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

BUNDLE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BUNDLE_ROOT / "simulator"))

from absmx_simulator.config import DEFAULT_CONFIG, validate_config  # noqa: E402
from absmx_simulator.datapaths import PRESETS, apply_preset  # noqa: E402
from absmx_simulator.hardware import run_analytic  # noqa: E402

DEFAULT_MODELS = [
    "opt-125m", "opt-350m", "opt-1.3b", "qwen3-4b", "qwen3-8b", "qwen3-32b",
]
DEFAULT_DATAPATHS = ["absmx", "a-mx", "b-mx", "cambricon-cim"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--datapaths", nargs="+", default=DEFAULT_DATAPATHS)
    parser.add_argument("--trace", type=Path, default=None,
                        help="absMX 的准入轨迹 CSV（仅作用于 absmx 通路）")
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--generated-tokens", type=int, default=128)
    parser.add_argument("--output-dir", type=Path,
                        default=BUNDLE_ROOT / "results" / "energy_matrix")
    return parser.parse_args()


def build_config(args: argparse.Namespace, model: str, datapath: str) -> Dict[str, Any]:
    config = copy.deepcopy(DEFAULT_CONFIG)
    config["meta"] = {
        "name": f"energy_{model}_{datapath}",
        "description": f"energy matrix: {datapath} datapath on {model}",
    }
    config["workload"]["model"] = model
    config["workload"]["mode"] = "both"
    config["workload"]["scope"] = "ffn"
    config["workload"]["seq_len"] = args.seq_len
    config["workload"]["context_len"] = args.seq_len
    config["workload"]["generated_tokens"] = args.generated_tokens

    # Admission trace applies only to absMX; apply_preset clears it for the
    # baselines, which have no admission controller.
    if datapath == "absmx" and args.trace is not None:
        config["policy"]["trace_csv"] = str(args.trace.resolve())

    apply_preset(config, datapath)
    validate_config(config)
    return config


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    unknown = [d for d in args.datapaths if d not in PRESETS]
    if unknown:
        raise KeyError(f"未知数据通路 {unknown}；可用：{sorted(PRESETS)}")

    rows: List[Dict[str, Any]] = []
    for model in args.models:
        for datapath in args.datapaths:
            config = build_config(args, model, datapath)
            result = run_analytic(config)
            summary = result["summary"]
            phases = {p["phase"]: p for p in summary["phase_summaries"]}
            row = {
                "model": model,
                "datapath": config["datapath"]["resolved_name"],
                "macro_energy_fj": config["datapath"]["macro_energy_fj"],
                "clocks_per_digit": config["datapath"]["macro_clocks_per_digit"],
                "admission": config["datapath"]["enable_admission"],
                "overall_tops_per_w": summary["effective_tops_per_w"],
                "prefill_tops_per_w": phases["prefill"]["effective_tops_per_w"],
                "decode_tops_per_w": phases["decode"]["effective_tops_per_w"],
                "prefill_energy_j": phases["prefill"]["energy_j"],
                "decode_energy_j": phases["decode"]["energy_j"],
                "total_energy_j": summary["total_energy_j"],
                "latency_s": summary["estimated_latency_s"],
                "area_mm2": result["area"]["estimated_chip_mm2"],
                "skip_fraction": phases["decode"]["skip_fraction"],
            }
            rows.append(row)

            out = args.output_dir / model
            out.mkdir(parents=True, exist_ok=True)
            (out / f"{datapath}.json").write_text(
                json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            print(
                f"[ok] {model}/{config['datapath']['resolved_name']}: "
                f"prefill {row['prefill_tops_per_w']:.4f} | "
                f"decode {row['decode_tops_per_w']:.4f} TOPS/W",
                flush=True,
            )

    summary_path = args.output_dir / "energy_matrix.csv"
    with summary_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {summary_path}")

    # Relative comparison against absMX per model, for the paper's table.
    rel_path = args.output_dir / "energy_matrix_relative.csv"
    by_model: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for row in rows:
        by_model.setdefault(row["model"], {})[row["datapath"]] = row
    rel_rows: List[Dict[str, Any]] = []
    for model, entries in by_model.items():
        absmx = entries.get("absMX")
        if not absmx:
            continue
        for name, row in entries.items():
            rel_rows.append({
                "model": model,
                "datapath": name,
                "prefill_tops_per_w": row["prefill_tops_per_w"],
                "decode_tops_per_w": row["decode_tops_per_w"],
                "absmx_over_this_prefill": (
                    absmx["prefill_tops_per_w"] / row["prefill_tops_per_w"]
                    if row["prefill_tops_per_w"] else ""
                ),
                "absmx_over_this_decode": (
                    absmx["decode_tops_per_w"] / row["decode_tops_per_w"]
                    if row["decode_tops_per_w"] else ""
                ),
            })
    with rel_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rel_rows[0].keys()))
        writer.writeheader()
        writer.writerows(rel_rows)
    print(f"wrote {rel_path}")


if __name__ == "__main__":
    main()
