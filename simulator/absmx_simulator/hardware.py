"""Analytic area, traffic, energy, and timing model for fixed-ADC absMX."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import asdict
from typing import Any, Dict, Iterable, List, Tuple

from absmx_power_model import EnergyParams, estimate_matmul_energy, logical_chip_bit_components

from .attention import include_host_attention
from .scheduler import ComputeMode, Policy, phase_of
from .workloads import build as build_workloads
from .workloads import dataflow_config, hardware_config, model_geometry


FJ_TO_J = 1e-15
PJ_TO_J = 1e-12


def _mode_metrics(modes: Iterable[ComputeMode], config: Dict[str, Any]) -> Dict[str, float]:
    modes = list(modes)
    active = sum(mode.fraction for mode in modes if mode.active)
    skip = 1.0 - active
    avg_precision = sum(mode.fraction * mode.precision_bits for mode in modes)
    avg_digit_cycles = sum(mode.fraction * mode.digit_cycles for mode in modes)
    return {
        "active_fraction": active,
        "skip_fraction": skip,
        "average_precision_bits": avg_precision,
        "average_digit_cycles": avg_digit_cycles,
        # Every admitted block executes the same original two-cycle 4-bit
        # digit path.  There is no radix or retained-precision scaling.
        "macro_cycle_energy_ratio": active,
        "activation_bit_ratio": active,
    }


def _scale_bits(components: Dict[str, int], ratios: Dict[str, float]) -> Dict[str, int]:
    return {
        key: int(round(value * ratios.get(key, 1.0)))
        for key, value in components.items()
    }


def _area_report(config: Dict[str, Any]) -> Dict[str, Any]:
    area = config["area"]
    hw = config["hardware"]
    base = float(area["calibrated_chip_mm2"])
    tile_count = int(area.get("tile_count", hw["chip_tiles"]))
    old_bpu_total = float(area["existing_bpu_per_tile_mm2"]) * tile_count
    controller_total = float(area["mx_controller_chip_mm2"])
    global_total = float(area["global_lut_and_control_mm2"])
    removed = old_bpu_total if bool(area["replace_existing_bpu"]) else 0.0
    new_total = base - removed + controller_total + global_total
    overhead = new_total - base
    provenance = dict(area.get("provenance", {}))
    assumption_backed = any(
        token in str(value).lower()
        for value in provenance.values()
        for token in ("assumption", "uncharacterized", "lower bound")
    )
    return {
        "calibrated_chip_mm2": base,
        "estimated_chip_mm2": new_total,
        "incremental_mm2": overhead,
        "incremental_percent": 100.0 * overhead / base if base else 0.0,
        "removed_existing_bpu_mm2": removed,
        "mx_controller_total_mm2": controller_total,
        "global_lut_and_control_mm2": global_total,
        "bpu_equivalents_of_increment": overhead / old_bpu_total if old_bpu_total else 0.0,
        "status": "assumption-backed estimate" if assumption_backed else "characterized",
        "provenance": provenance,
    }


def _latency_cycles(modes: List[ComputeMode], phase: str, config: Dict[str, Any]) -> float:
    latency = config["latency"]
    hw = config["hardware"]
    # The datapath preset sets clocks per 4-bit input digit: absMX and a-MX
    # spend 1 pre-MAC + 1 MAC + 10 conversion clocks, while the all-digital
    # b-MX datapath needs no conversion phase.
    datapath_clocks = config.get("datapath", {}).get("macro_clocks_per_digit")
    if datapath_clocks is not None:
        digit_clocks = float(datapath_clocks)
    else:
        digit_clocks = (
            float(hw["fixed_adc_conversion_clocks"])
            + float(hw["pre_mac_clocks"])
            + float(hw["charge_mac_clocks"])
        )
    effective_digit_cycles = sum(mode.fraction * mode.digit_cycles for mode in modes)

    if latency["model"] == "legacy47":
        cycles = float(latency["legacy_clocks_per_tile"]) + (effective_digit_cycles - 2.0) * digit_clocks
    else:
        overhead_key = f"{phase}_phase_overhead_clocks"
        cycles = float(latency[overhead_key]) + effective_digit_cycles * digit_clocks
    return max(cycles, 0.0)


def _energy_params(config: Dict[str, Any]) -> EnergyParams:
    energy = config["energy"]
    return EnergyParams(
        chip_sram_rw_per_bit_fj=float(energy["chip_sram_rw_fj_per_bit"]),
        tile_reg_write_per_bit_fj=float(energy["tile_reg_write_fj_per_bit"]),
        cim_macro_compute_fj=float(energy["macro_baseline_fj"]),
        tile_other_compute_fj=float(energy["hybrid_adder_fj_per_tile_invocation"]),
        numeric_weight_update_per_window_fj=float(energy["numeric_weight_update_fj_per_window"]),
        numeric_input_update_per_vector_fj=float(energy["numeric_input_update_fj_per_vector"]),
    )


def _phase_calibration(
    baseline: Any,
    phase: str,
    config: Dict[str, Any],
) -> Tuple[float, float | None]:
    """Return the paper-anchor scale for modeled core energy.

    The factor is derived from the original p=8,r=4 row before controller, HBM,
    and leakage additions. This preserves explicit new-hardware costs while
    making the reference GEMM/GEMV operating point match Table V.
    """

    calibration = config["calibration"]
    if not bool(calibration["enabled"]):
        return 1.0, None
    target = float(calibration["phase_tops_per_w"][phase])
    target_energy_fj = baseline.useful_ops / target * 1.0e3
    raw_energy_fj = baseline.total_energy_fj
    factor = target_energy_fj / raw_energy_fj if raw_energy_fj else 1.0
    return factor, target


def run_analytic(config: Dict[str, Any]) -> Dict[str, Any]:
    """Run the complete analytic estimate and return a JSON-serializable result."""

    hw = hardware_config(config)
    dataflow = dataflow_config(config)
    energy = config["energy"]
    policy = Policy(config["policy"])
    workloads = build_workloads(config)
    legacy_energy = _energy_params(config)
    rows: List[Dict[str, Any]] = []

    totals: Dict[str, float] = defaultdict(float)
    mode_totals: Dict[Tuple[int, int], float] = defaultdict(float)
    total_latency_s = 0.0

    for workload in workloads:
        baseline = estimate_matmul_energy(workload, hw, legacy_energy, dataflow)
        scope = config["workload"]["scope"]
        cim_attention = scope in {"ffn_attention", "model_matmuls"} and workload.kind in {
            "q_projection", "k_projection", "v_projection", "output_projection", "qk", "pv"
        }
        # Legacy attention results had no attention trace. The full-model
        # path couples a measured mode mixture for each operator and phase.
        modes = [ComputeMode(8, 4, 1.0)] if scope == "ffn_attention" and cim_attention else policy.modes_for(workload.name)
        metrics = _mode_metrics(modes, config)
        phase = phase_of(workload.name)
        phase_energy_scale, phase_target_tops_per_w = (1.0, None)
        if scope != "model_matmuls" and not cim_attention:
            phase_energy_scale, phase_target_tops_per_w = _phase_calibration(baseline, phase, config)
        # Review decision 2026-07-24 (P0-C): EFAC filters payloads at the chip
        # boundary before any on-chip movement, so admitted-fraction scaling
        # applies to input, weight, and shared-exponent traffic (rejected
        # blocks' exponents are consumed inside EFAC and never propagate).
        # Final outputs are always written back once per output element, so
        # output traffic does not scale with admission; the only exception is
        # the degenerate all-skip case where no result is produced at all.
        admission_ratio = metrics["active_fraction"]
        output_ratio = 1.0 if admission_ratio > 0.0 else 0.0

        chip_base = {
            "input": baseline.chip_input_bits,
            "weight": baseline.chip_weight_bits,
            "output": baseline.chip_output_bits,
            "scale": baseline.chip_scale_bits,
        }
        tile_base = {
            "input": baseline.tile_input_bits,
            "weight": baseline.tile_weight_bits,
            "output": baseline.tile_output_bits,
            "scale": baseline.tile_scale_bits,
        }
        traffic_ratios = {
            "input": admission_ratio,
            "weight": admission_ratio,
            "output": output_ratio,
            "scale": admission_ratio,
        }
        if scope == "model_matmuls":
            # Exponent/alignment metadata is consumed even for rejected blocks.
            traffic_ratios["scale"] = 1.0
            # Shared input and reused weights are kept at their modeled load
            # counts when only aggregate output-block admission is available.
            if workload.n > 1:
                traffic_ratios["input"] = 1.0
            if workload.m > 1 and dataflow.weight_reuse_across_m:
                traffic_ratios["weight"] = 1.0
        chip_bits = _scale_bits(chip_base, traffic_ratios)
        tile_bits = _scale_bits(tile_base, traffic_ratios)

        # Review decision 2026-07-24 (P0-F): a skipped bank inside an invoked
        # macro refunds only its per-bank ADC energy (1.15 pJ per 32x16
        # invocation); the shared DAC drive and array activity of the
        # invocation are still paid.  A wave with no admitted bank is never
        # dispatched and pays nothing.
        banks_per_macro = int(config["hardware"]["adcs_per_macro"])
        skip_fraction = 1.0 - admission_ratio
        adc_skip_refund_fj = (
            baseline.macro_invocations
            * banks_per_macro
            * skip_fraction
            * float(energy["adc_skip_saving_fj_per_block"])
        )
        if admission_ratio <= 0.0:
            macro_energy_raw_fj = 0.0
            adc_skip_refund_fj = 0.0
        else:
            per_invocation_fj = max(
                float(energy["macro_baseline_fj"])
                - banks_per_macro
                * skip_fraction
                * float(energy["adc_skip_saving_fj_per_block"]),
                0.0,
            )
            macro_energy_raw_fj = baseline.macro_invocations * per_invocation_fj
        tile_other_energy_raw_fj = (
            baseline.tile_invocations
            * float(energy["hybrid_adder_fj_per_tile_invocation"])
            * admission_ratio
        )
        # One chip-shared controller serves the complete 4x4 tile array.  It
        # runs once per parallel chip wave, not once per individual tile.
        waves = workload.serial_rounds * math.ceil(
            baseline.tile_invocations // workload.serial_rounds / hw.chip_tiles
        )
        mx_controller_invocations = waves
        mx_controller_energy_fj = (
            mx_controller_invocations
            * float(energy["mx_controller_fj_per_chip_wave"])
        )
        chip_sram_energy_raw_fj = sum(chip_bits.values()) * float(energy["chip_sram_rw_fj_per_bit"])
        tile_reg_energy_raw_fj = sum(tile_bits.values()) * float(energy["tile_reg_write_fj_per_bit"])
        numeric_weight_energy_raw_fj = (
            baseline.weight_update_count
            * float(energy["numeric_weight_update_fj_per_window"])
            * admission_ratio
        )
        numeric_input_energy_raw_fj = (
            baseline.input_update_count
            * float(energy["numeric_input_update_fj_per_vector"])
            * admission_ratio
        )
        uncalibrated_core_energy_fj = sum(
            (
                macro_energy_raw_fj,
                tile_other_energy_raw_fj,
                chip_sram_energy_raw_fj,
                tile_reg_energy_raw_fj,
                numeric_weight_energy_raw_fj,
                numeric_input_energy_raw_fj,
            )
        )
        macro_energy_fj = macro_energy_raw_fj * phase_energy_scale
        tile_other_energy_fj = tile_other_energy_raw_fj * phase_energy_scale
        chip_sram_energy_fj = chip_sram_energy_raw_fj * phase_energy_scale
        tile_reg_energy_fj = tile_reg_energy_raw_fj * phase_energy_scale
        numeric_weight_energy_fj = numeric_weight_energy_raw_fj * phase_energy_scale
        numeric_input_energy_fj = numeric_input_energy_raw_fj * phase_energy_scale
        calibrated_core_energy_fj = uncalibrated_core_energy_fj * phase_energy_scale
        if scope == "model_matmuls":
            # External tensors cross the boundary once per logical operand
            # load, not once per on-chip resident window. The exponent
            # metadata has to be read before the admission decision.
            external = logical_chip_bit_components(workload, dataflow)
            paid = admission_ratio if config["dataflow"]["prune_hbm_traffic"] else 1.0
            if phase == "prefill" and workload.m > 1:
                # A shared operand can be required by any query in this GEMM.
                weight_fraction = 1.0
            else:
                weight_fraction = paid
            hbm_bits = sum(_scale_bits(external, {
                "input": 1.0 if workload.n > 1 else paid,
                "weight": weight_fraction, "scale": 1.0, "output": 1.0,
            }).values())
        elif bool(config["dataflow"]["prune_hbm_traffic"]):
            hbm_bits = sum(chip_bits.values())
        else:
            hbm_bits = sum(chip_base.values())
        hbm_energy_fj = hbm_bits * float(energy["hbm_pj_per_bit"]) * 1000.0

        total_energy_fj = sum(
            (
                macro_energy_fj,
                tile_other_energy_fj,
                chip_sram_energy_fj,
                tile_reg_energy_fj,
                numeric_weight_energy_fj,
                numeric_input_energy_fj,
                mx_controller_energy_fj,
                hbm_energy_fj,
            )
        )
        cycles_per_tile = _latency_cycles(modes, phase, config)
        latency_s = (
            waves
            * cycles_per_tile
            / hw.frequency_hz
        )
        total_latency_s += latency_s

        adc_conversions = (
            baseline.macro_invocations
            * metrics["average_digit_cycles"]
            * int(config["hardware"]["adcs_per_macro"])
        )
        active_macros = baseline.macro_invocations * metrics["active_fraction"]
        skipped_macros = baseline.macro_invocations - active_macros

        row = {
            "name": workload.name,
            "kind": workload.kind,
            "cim_attention": cim_attention,
            "phase": phase,
            "m": workload.m,
            "k": workload.k,
            "n": workload.n,
            "repetitions": workload.repetitions,
            "serial_rounds": workload.serial_rounds,
            "useful_macs": workload.useful_macs,
            "useful_ops": workload.useful_ops,
            "tile_invocations": baseline.tile_invocations,
            "macro_invocations": baseline.macro_invocations,
            "active_macro_invocations": active_macros,
            "skipped_macro_invocations": skipped_macros,
            "mapped_macs": baseline.mapped_macs,
            "utilization": baseline.utilization,
            "modes": [mode.to_dict() for mode in modes],
            **metrics,
            "phase_target_tops_per_w": phase_target_tops_per_w,
            "phase_core_energy_scale": phase_energy_scale,
            "uncalibrated_core_energy_fj": uncalibrated_core_energy_fj,
            "calibrated_core_energy_fj": calibrated_core_energy_fj,
            "adc_conversions": adc_conversions,
            "mx_controller_invocations": mx_controller_invocations,
            "baseline_chip_bits": sum(chip_base.values()),
            "chip_sram_bits": sum(chip_bits.values()),
            "chip_input_bits": chip_bits["input"],
            "chip_weight_bits": chip_bits["weight"],
            "chip_output_bits": chip_bits["output"],
            "chip_scale_bits": chip_bits["scale"],
            "baseline_tile_bits": sum(tile_base.values()),
            "tile_reg_bits": sum(tile_bits.values()),
            "hbm_bits": hbm_bits,
            "adc_skip_refund_fj": adc_skip_refund_fj,
            "macro_energy_fj": macro_energy_fj,
            "hybrid_adder_energy_fj": tile_other_energy_fj,
            "tile_other_energy_fj": tile_other_energy_fj,
            "chip_sram_energy_fj": chip_sram_energy_fj,
            "tile_reg_energy_fj": tile_reg_energy_fj,
            "numeric_weight_update_energy_fj": numeric_weight_energy_fj,
            "numeric_input_update_energy_fj": numeric_input_energy_fj,
            "mx_controller_energy_fj": mx_controller_energy_fj,
            "hbm_energy_fj": hbm_energy_fj,
            "total_energy_fj": total_energy_fj,
            "effective_tops_per_w": (
                workload.useful_ops / (total_energy_fj * FJ_TO_J) / 1.0e12
                if total_energy_fj else 0.0
            ),
            "cycles_per_tile_invocation": cycles_per_tile,
            "latency_s": latency_s,
        }
        rows.append(row)

        for key in (
            "useful_macs", "useful_ops", "tile_invocations", "macro_invocations",
            "active_macro_invocations", "skipped_macro_invocations", "mapped_macs",
            "adc_conversions", "mx_controller_invocations",
            "baseline_chip_bits", "chip_sram_bits", "baseline_tile_bits", "tile_reg_bits",
            "hbm_bits", "adc_skip_refund_fj", "macro_energy_fj", "hybrid_adder_energy_fj",
            "tile_other_energy_fj", "mx_controller_energy_fj", "chip_sram_energy_fj",
            "tile_reg_energy_fj", "numeric_weight_update_energy_fj",
            "numeric_input_update_energy_fj", "hbm_energy_fj", "total_energy_fj",
            "uncalibrated_core_energy_fj", "calibrated_core_energy_fj",
        ):
            totals[key] += float(row[key])
        for mode in modes:
            mode_totals[(mode.precision_bits, mode.digit_bits)] += (
                baseline.macro_invocations * mode.fraction
            )

    dynamic_energy_fj = totals["total_energy_fj"]
    leakage_power_w = float(energy["chip_leakage_power_w"])
    leakage_energy_fj = leakage_power_w * total_latency_s / FJ_TO_J
    totals["dynamic_energy_fj"] = dynamic_energy_fj
    totals["leakage_energy_fj"] = leakage_energy_fj
    totals["total_energy_fj"] = dynamic_energy_fj + leakage_energy_fj
    total_energy_j = totals["total_energy_fj"] * FJ_TO_J
    useful_ops = totals["useful_ops"]
    phase_summaries = []
    for phase in ("prefill", "decode"):
        selected = [row for row in rows if row["phase"] == phase]
        if not selected:
            continue
        phase_ops = sum(row["useful_ops"] for row in selected)
        phase_energy_fj = sum(row["total_energy_fj"] for row in selected)
        phase_latency = sum(row["latency_s"] for row in selected)
        phase_total_energy_j = phase_energy_fj * FJ_TO_J + leakage_power_w * phase_latency
        ffn = [row for row in selected if row["kind"].startswith("ffn_")]
        ffn_time = sum(row["latency_s"] for row in ffn)
        attention = [row for row in selected if row["cim_attention"]]
        phase_macro_invocations = sum(row["macro_invocations"] for row in selected)
        phase_skipped_macros = sum(row["skipped_macro_invocations"] for row in selected)
        phase_summaries.append(
            {
                "phase": phase,
                "useful_ops": phase_ops,
                "energy_fj": phase_energy_fj,
                "energy_j": phase_energy_fj * FJ_TO_J,
                "total_energy_j": phase_total_energy_j,
                "latency_s": phase_latency,
                "ffn_latency_s": ffn_time,
                "ffn_energy_j": (
                    sum(row["total_energy_fj"] for row in ffn) * FJ_TO_J + leakage_power_w * ffn_time
                ),
                "cim_attention_macs": sum(row["useful_macs"] for row in attention),
                "cim_attention_mapped_macs": sum(row["mapped_macs"] for row in attention),
                "cim_attention_latency_s": sum(row["latency_s"] for row in attention),
                "cim_attention_dynamic_energy_j": sum(row["total_energy_fj"] for row in attention) * FJ_TO_J,
                "effective_tops_per_w": (
                    phase_ops / phase_total_energy_j / 1.0e12
                    if phase_total_energy_j else 0.0
                ),
                "skip_fraction": (
                    phase_skipped_macros / phase_macro_invocations
                    if phase_macro_invocations else 0.0
                ),
                "macro_energy_fj": sum(row["macro_energy_fj"] for row in selected),
                "hybrid_adder_energy_fj": sum(
                    row["hybrid_adder_energy_fj"] for row in selected
                ),
                "mx_controller_energy_fj": sum(
                    row["mx_controller_energy_fj"] for row in selected
                ),
                "chip_sram_energy_fj": sum(
                    row["chip_sram_energy_fj"] for row in selected
                ),
                "tile_reg_energy_fj": sum(
                    row["tile_reg_energy_fj"] for row in selected
                ),
                "numeric_weight_update_energy_fj": sum(
                    row["numeric_weight_update_energy_fj"] for row in selected
                ),
                "numeric_input_update_energy_fj": sum(
                    row["numeric_input_update_energy_fj"] for row in selected
                ),
                "hbm_energy_fj": sum(row["hbm_energy_fj"] for row in selected),
                "chip_sram_bits": sum(row["chip_sram_bits"] for row in selected),
                "tile_reg_bits": sum(row["tile_reg_bits"] for row in selected),
                "external_transfer_bits": sum(row["hbm_bits"] for row in selected),
                "leakage_energy_fj": leakage_power_w * phase_latency / FJ_TO_J,
                "paper_anchor_tops_per_w": (
                    float(config["calibration"]["phase_tops_per_w"][phase])
                    if bool(config["calibration"]["enabled"]) else None
                ),
            }
        )
    summary = {
        "model": config["workload"]["model"],
        "mode": config["workload"]["mode"],
        "scope": config["workload"]["scope"],
        "fixed_adc": {
            "bits": int(config["hardware"]["fixed_adc_bits"]),
            "conversion_clocks": int(config["hardware"]["fixed_adc_conversion_clocks"]),
            "adaptive": False,
        },
        **dict(totals),
        "total_energy_j": total_energy_j,
        "chip_leakage_power_w": leakage_power_w,
        "estimated_latency_s": total_latency_s,
        "average_power_w": total_energy_j / total_latency_s if total_latency_s else 0.0,
        "effective_tops_per_w": useful_ops / total_energy_j / 1e12 if total_energy_j else 0.0,
        "effective_tops": useful_ops / total_latency_s / 1e12 if total_latency_s else 0.0,
        "chip_traffic_reduction_fraction": (
            1.0 - totals["chip_sram_bits"] / totals["baseline_chip_bits"]
            if totals["baseline_chip_bits"] else 0.0
        ),
        "tile_traffic_reduction_fraction": (
            1.0 - totals["tile_reg_bits"] / totals["baseline_tile_bits"]
            if totals["baseline_tile_bits"] else 0.0
        ),
        "mode_distribution_by_macro_invocation": [
            {
                "precision_bits": precision,
                "digit_bits": digit,
                "macro_invocations": count,
                "fraction": count / totals["macro_invocations"] if totals["macro_invocations"] else 0.0,
            }
            for (precision, digit), count in sorted(mode_totals.items())
        ],
        "phase_summaries": phase_summaries,
    }
    if config["host_attention"]["enabled"]:
        include_host_attention(config, model_geometry(config), summary)
    return {
        "simulator": "absmx_simulator",
        "version": "0.3.2",
        "configuration_name": config["meta"]["name"],
        "area": _area_report(config),
        "summary": summary,
        "workloads": rows,
        "provenance": {
            "energy": config["energy"].get("provenance", {}),
            "area": config["area"].get("provenance", {}),
            "calibration": config["calibration"].get("provenance", {}),
            "fixed_adc_model": config["fixed_adc_model"].get("provenance", {}),
        },
        "modeling_status": {
            "hardware": "analytic",
            "adc": "fixed original SC-ADC; no adaptive-ADC model",
            "phase_energy_calibration": (
                "paper Table V GEMM/GEMV anchors" if config["calibration"]["enabled"]
                else "disabled"
            ),
            "mx_controller": (
                "one controller shared by the 4x4 tile array; charged once per "
                "parallel chip wave at the user-supplied 350.853 pJ"
            ),
            "admission": (
                "fixed p=8,r=4 execution or skip; skipped payloads pay no input/"
                "weight/scale transport or numeric-update energy; final output "
                "write-back is not skipped; a skipped bank inside an invoked "
                "macro refunds 1.15 pJ of per-bank ADC energy while shared "
                "invocation costs remain; an all-skip wave is not dispatched"
            ),
            "accuracy": "not evaluated by analytic command",
        },
    }
