"""MX-controller admission decisions for a fixed 2x4-bit MXINT8 path."""

from __future__ import annotations

import csv
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


@dataclass(frozen=True)
class ComputeMode:
    precision_bits: int
    digit_bits: int
    fraction: float

    @property
    def digit_cycles(self) -> int:
        return 0 if self.precision_bits == 0 else 2

    @property
    def active(self) -> bool:
        return self.precision_bits > 0

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["digit_cycles"] = self.digit_cycles
        return data


def phase_of(workload_name: str) -> str:
    return "decode" if "decode" in workload_name.lower() else "prefill"


class Policy:
    """Resolve per-workload admit/skip mixtures and exponent-gap rules.

    The earlier 8x1-bit, 4x2-bit, and 2x4-bit selection was removed.  Every
    admitted block now uses full MXINT8 with two fixed 4-bit input cycles.
    """

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.default_modes = self._parse_modes(config.get("default_modes", []))
        self.overrides = {
            key: self._parse_modes(value) for key, value in config.get("overrides", {}).items()
        }
        self.trace_rows = self._load_trace(config.get("trace_csv"))
        self.importance_rules = sorted(
            config.get("importance_rules", []),
            key=lambda item: float(item["min_exponent_gap"]),
            reverse=True,
        )
        self.group_size_blocks = int(config.get("group_size_blocks", 8))
        # Budget-rule admission (2026-07-24): reject blocks greedily from the
        # largest exponent gap while the cumulative rejected weight
        # sum(2^-gap) stays within the per-output error budget epsilon.
        self.admission_rule = str(config.get("admission_rule", "threshold"))
        self.error_budget = float(config.get("error_budget", 0.015625))

    @staticmethod
    def _parse_modes(rows: Iterable[Dict[str, Any]]) -> List[ComputeMode]:
        modes: List[ComputeMode] = []
        for row in rows:
            precision = int(row["precision_bits"])
            digit = int(row.get("digit_bits", 4))
            if precision not in {0, 8} or digit != 4:
                raise ValueError(
                    "Admission-only scheduling accepts only skip (p=0,r=4) "
                    "or fixed MXINT8 (p=8,r=4)"
                )
            modes.append(
                ComputeMode(
                    precision_bits=precision,
                    digit_bits=4,
                    fraction=float(row.get("fraction", 1.0)),
                )
            )
        return modes

    def _load_trace(self, path: Optional[str]) -> List[Dict[str, Any]]:
        if not path:
            return []
        trace_path = Path(path)
        if not trace_path.exists():
            raise FileNotFoundError(f"Policy trace not found: {trace_path}")
        rows: List[Dict[str, Any]] = []
        with trace_path.open("r", encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                rows.append(
                    {
                        "phase": row.get("phase", "*").strip().lower() or "*",
                        "workload_pattern": row.get("workload_pattern", "*").strip().lower() or "*",
                        "precision_bits": int(row["precision_bits"]),
                        "digit_bits": int(row["digit_bits"]),
                        "fraction": float(row["fraction"]),
                    }
                )
        return rows

    def modes_for(self, workload_name: str) -> List[ComputeMode]:
        name = workload_name.lower()
        phase = phase_of(name)
        matched_trace = [
            row for row in self.trace_rows
            if row["phase"] in {"*", phase}
            and (row["workload_pattern"] == "*" or row["workload_pattern"] in name)
        ]
        if matched_trace:
            modes = self._parse_modes(matched_trace)
            self._check_sum(modes, f"trace for {workload_name}")
            return modes

        matches = [(key, value) for key, value in self.overrides.items() if key.lower() in name]
        if matches:
            # The longest substring is the most specific override.
            modes = max(matches, key=lambda item: len(item[0]))[1]
            self._check_sum(modes, f"override for {workload_name}")
            return modes
        return self.default_modes

    @staticmethod
    def _check_sum(modes: Iterable[ComputeMode], label: str) -> None:
        total = sum(mode.fraction for mode in modes)
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Mode fractions in {label} sum to {total}, expected 1.0")

    def mode_for_exponent_gap(self, gap: float) -> ComputeMode:
        for rule in self.importance_rules:
            if gap >= float(rule["min_exponent_gap"]):
                precision = int(rule["precision_bits"])
                if precision not in {0, 8}:
                    raise ValueError("MX-controller rules may only admit p=8 or skip p=0")
                return ComputeMode(
                    precision,
                    4,
                    1.0,
                )
        raise ValueError("importance_rules must cover exponent gap 0")
