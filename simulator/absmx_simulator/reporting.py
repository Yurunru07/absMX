"""Console and file reporting for the absMX simulator."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List


def write_json(path: str | Path, data: Dict[str, Any]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, allow_nan=True)
    return path.resolve()


def write_workload_csv(path: str | Path, rows: Iterable[Dict[str, Any]]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    flat_rows: List[Dict[str, Any]] = []
    for row in rows:
        flat = {key: value for key, value in row.items() if key != "modes"}
        flat["modes"] = json.dumps(row.get("modes", []), ensure_ascii=False)
        flat_rows.append(flat)
    if not flat_rows:
        return path.resolve()
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(flat_rows[0]))
        writer.writeheader()
        writer.writerows(flat_rows)
    return path.resolve()


def write_records_csv(path: str | Path, rows: Iterable[Dict[str, Any]]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    if not rows:
        return path.resolve()
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path.resolve()


def print_analytic(result: Dict[str, Any]) -> None:
    summary = result["summary"]
    area = result["area"]
    print("absMX fixed-ADC analytic simulation")
    print(f"  Model/scope:          {summary['model']} / {summary['mode']} / {summary['scope']}")
    print(f"  ADC:                  fixed {summary['fixed_adc']['bits']}-bit, "
          f"{summary['fixed_adc']['conversion_clocks']} conversion clocks")
    print(f"  Chip area:            {area['estimated_chip_mm2']:.6f} mm^2 "
          f"({area['incremental_percent']:+.3f}%, {area['status']})")
    print(f"  Total energy:         {summary['total_energy_j']:.9g} J")
    if summary.get("chip_leakage_power_w", 0.0):
        print(f"  Leakage power input:  {summary['chip_leakage_power_w']:.6f} W")
    print(f"  Estimated latency:    {summary['estimated_latency_s']:.9g} s")
    print(f"  Average power:        {summary['average_power_w']:.6f} W")
    print(f"  Effective throughput: {summary['effective_tops']:.6f} TOPS")
    print(f"  Effective efficiency: {summary['effective_tops_per_w']:.6f} TOPS/W")
    print(f"  Chip traffic saved:   {100*summary['chip_traffic_reduction_fraction']:.4f}%")
    print(f"  Tile traffic saved:   {100*summary['tile_traffic_reduction_fraction']:.4f}%")
    print(f"  ADC conversions:      {summary['adc_conversions']:,.0f}")
    print(f"  MX controller energy: {summary['mx_controller_energy_fj'] * 1e-15:.9g} J")
    print(f"  Hybrid-adder energy:  {summary['hybrid_adder_energy_fj'] * 1e-15:.9g} J")
    print("  Phase efficiency:")
    for phase in summary.get("phase_summaries", []):
        anchor = phase.get("paper_anchor_tops_per_w")
        anchor_text = f", paper anchor={anchor:.2f}" if anchor is not None else ""
        print(
            f"    {phase['phase']}: {phase['effective_tops_per_w']:.6f} TOPS/W"
            f"{anchor_text}"
        )
    host = summary.get("host_attention")
    if host:
        print(f"  Attention MAC device: {host['attention_mac_device']}")
        for name, phase in host["phases"].items():
            attention = phase["attention"]
            combined_time = phase["ffn_plus_attention_latency_s"]
            combined_energy = phase["ffn_plus_attention_energy_j"]
            print(
                f"    {name}: {phase['cim_attention_macs']:,} attention CIM MACs, "
                f"{attention['total_macs']:,} host MACs, "
                f"{attention['host_cim_transfer_bytes']:,} link bytes, "
                f"FFN + attention s={combined_time}, J={combined_energy}"
            )
    print("  Admission distribution:")
    for row in summary["mode_distribution_by_macro_invocation"]:
        label = "admit" if row["precision_bits"] == 8 else "skip"
        print(
            f"    {label} (fixed p={row['precision_bits']}, r={row['digit_bits']}): "
            f"{100*row['fraction']:.4f}%"
        )


def print_accuracy(result: Dict[str, Any]) -> None:
    print("absMX local-model accuracy simulation")
    print(f"  Device/dtype:         {result['device']} / {result['dtype']}")
    baseline = result.get("baseline")
    if baseline:
        print(f"  Baseline perplexity:  {baseline['perplexity']:.6f}")
    scheduled = result["scheduled_mxint8"]
    print(f"  Scheduled perplexity: {scheduled['perplexity']:.6f}")
    if result.get("comparison"):
        print(f"  PPL delta:            {result['comparison']['absolute_perplexity_delta']:+.6f} "
              f"({100*result['comparison']['relative_perplexity_delta']:+.3f}%)")
    print(f"  Evaluated tokens:     {scheduled['prediction_tokens']}")
    print(f"  Scheduled blocks:     {result['scheduler_stats']['total_scheduled_activation_blocks']:,}")
    fixed_adc = result["scheduler_stats"].get("fixed_adc_stats", {})
    if fixed_adc.get("adc_conversions", 0.0):
        print(f"  Numeric ADC converts: {fixed_adc['adc_conversions']:,.0f}")
        print(f"  ADC partial SQNR:     {fixed_adc['partial_adc_sqnr_db']:.3f} dB")
        if fixed_adc.get("saturation_modeled", False):
            print(f"  ADC saturation:       {100*fixed_adc['saturation_rate']:.6f}%")
        else:
            print("  ADC saturation:       not modeled by SNDR surrogate")
        print(f"  ADC transfer model:   {fixed_adc.get('transfer_model', 'unknown')}")
    print(f"  Admission model:      {result['modeling_status']['admission']}")
