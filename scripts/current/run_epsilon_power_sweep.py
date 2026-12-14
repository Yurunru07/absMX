#!/usr/bin/env python3
"""对每个预算 epsilon 运行解析功耗模型，汇总能效随 epsilon 的变化。

先运行 opt350m_wikitext2_budget_sweep.py 生成各 epsilon 的策略轨迹，
再运行本脚本。输出 results/epsilon_power/epsilon_power_summary.csv。

用法（在审查包根目录）：
    PYTHONPATH=simulator python scripts/current/run_epsilon_power_sweep.py
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

BUNDLE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BUNDLE_ROOT / "simulator"))

from absmx_simulator.config import load_config  # noqa: E402
from absmx_simulator.hardware import run_analytic  # noqa: E402

BASE_CONFIG = BUNDLE_ROOT / "configs" / "review_candidates" / "opt350m_wikitext2_group32_power.yaml"
TRACE_DIR = BUNDLE_ROOT / "traces"
OUTPUT_DIR = BUNDLE_ROOT / "results" / "epsilon_power"
EPSILON_EXPONENTS = [8, 7, 6, 5, 4]


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    # epsilon = 0: admission disabled, exact MXINT8 reference.
    points: list[tuple[str, Path | None]] = [("off", None)]
    for q in EPSILON_EXPONENTS:
        trace = TRACE_DIR / f"opt350m_wikitext2_group32_budget_2m{q}_trace.csv"
        if not trace.exists():
            raise FileNotFoundError(
                f"缺少 {trace}；请先运行 opt350m_wikitext2_budget_sweep.py"
            )
        points.append((f"2^-{q}", trace))

    for label, trace in points:
        config = load_config(BASE_CONFIG)
        config["policy"]["trace_csv"] = str(trace) if trace else None
        result = run_analytic(config)
        summary = result["summary"]
        phases = {p["phase"]: p for p in summary["phase_summaries"]}
        rows.append(
            {
                "epsilon": label,
                "overall_tops_per_w": summary["effective_tops_per_w"],
                "prefill_tops_per_w": phases["prefill"]["effective_tops_per_w"],
                "decode_tops_per_w": phases["decode"]["effective_tops_per_w"],
                "prefill_energy_j": phases["prefill"]["energy_j"],
                "decode_energy_j": phases["decode"]["energy_j"],
                "skip_fraction": phases["decode"]["skip_fraction"],
                "chip_traffic_reduction": summary["chip_traffic_reduction_fraction"],
            }
        )
        print(
            f"eps={label}: prefill {rows[-1]['prefill_tops_per_w']:.4f} | "
            f"decode {rows[-1]['decode_tops_per_w']:.4f} TOPS/W | "
            f"skip {rows[-1]['skip_fraction']:.4%}",
            flush=True,
        )

    out = OUTPUT_DIR / "epsilon_power_summary.csv"
    with out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
