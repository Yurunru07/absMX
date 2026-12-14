"""Configuration loading, validation, and provenance helpers."""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any, Dict, Iterable

import yaml

from .attention import validate_attention


DEFAULT_CONFIG: Dict[str, Any] = {
    "meta": {
        "name": "absmx_mx_controller_admission_only",
        "description": (
            "Admission-only absMX with a fixed two-cycle 4-bit-digit MXINT8 path "
            "and an always-on external MX controller."
        ),
    },
    "workload": {
        "model": "opt-350m",
        "mode": "both",
        "scope": "ffn",
        "batch_size": 1,
        "seq_len": 512,
        "context_len": 512,
        "generated_tokens": 1,
        "include_attention": False,
        "include_lm_head": False,
        "attention_query_tile": 64,
    },
    "host_attention": {
        "enabled": False,
        "kv_bytes_per_element": 2,
        "weight_bytes_per_element": 2,
        "link_bytes_per_element": 2,
        "mac_per_s": None,
        "softmax_elements_per_s": None,
        "vector_elements_per_s": None,
        "memory_bytes_per_s": None,
        "link_bytes_per_s": None,
        "pj_per_mac": None,
        "pj_per_softmax_element": None,
        "pj_per_vector_element": None,
        "pj_per_memory_byte": None,
        "pj_per_link_byte": None,
        "provenance": None,
    },
    "hardware": {
        "tile_k": 256,
        "tile_n": 16,
        "macros_per_tile": 8,
        "chip_tiles": 16,
        "resident_k": 1024,
        "resident_n": 64,
        "frequency_hz": 1.0e9,
        "mx_block_size": 32,
        "adcs_per_macro": 16,
        "fixed_adc_bits": 6,
        "fixed_adc_conversion_clocks": 10,
        "pre_mac_clocks": 1,
        "charge_mac_clocks": 1,
    },
    "fixed_adc_model": {
        "input_mapping": "full_scale",
        "reference_digit_bits": 4,
        "full_scale_fraction": 0.04,
        "transfer_model": "paper_sndr_surrogate",
        "paper_sndr_db": 37.0,
        "paper_enob_bits": 5.85,
        "quantizer": "signed_symmetric",
        "nonideality_model": "none",
        # Array-side MBS weighting error: zero-mean Gaussian on the partial
        # sum before conversion.  Sigma = 0.741 mV (Fig. 14(c) Monte-Carlo
        # std, middle of the three probed voltages) over the ~900 mV
        # compute-line range = 8.23e-4 of ADC full scale.
        "mbs_error_enabled": False,
        "mbs_sigma_full_scale_fraction": 0.000823,
        # Stochastic-stream error: the low sc_field_bits of every conversion
        # are carried by a length-L Bernoulli stream (unbiased, variance
        # r(1-r)/L), matching the paper's L=7, 3-bit stochastic phase.
        "sc_stream_enabled": False,
        "sc_stream_length": 7,
        "sc_field_bits": 3,
        "attention_hardware_errors": True,
        "attention_calibration": {},
        "provenance": {
            "mbs_error_enabled": "2026-07-24: user-selected middle MC std (0.741 mV @450mV, Fig. 14(c))",
            "sc_stream_enabled": "2026-07-24: binomial simulation of the L=7 stochastic phase",
            "input_mapping": "fixed 4-bit digit input uses the original DAC/ADC full-scale mapping",
            "reference_digit_bits": "paper: original activation path uses two 4-bit DAC cycles",
            "full_scale_fraction": (
                "2026-07-24 workload calibration: physical reference spans the "
                "0-900 mV CL swing, but the effective signal window is set so "
                "typical OPT/WikiText-2 partial sums use ~50% of ADC codes "
                "(measured utilization 0.131 at f=0.15 -> f=0.04)"
            ),
            "transfer_model": "paper-calibrated statistical surrogate for E2E; fixed_range_quantizer remains available as a stress model",
            "paper_sndr_db": "absMX paper Fig. 14(g): SNDR 37.0 dB at 100 MS/s",
            "paper_enob_bits": "absMX paper Fig. 14(g): ENOB 5.85 bit",
            "quantizer": "derived fixed 6-bit signed partial-sum model",
            "nonideality_model": "none by default; use existing_probabilistic only as an approximation",
        },
    },
    "area": {
        "calibrated_chip_mm2": 5.858,
        "tile_count": 16,
        "calibrated_tile_mm2": 0.1859,
        "existing_bpu_per_tile_mm2": 0.0136,
        "replace_existing_bpu": True,
        "mx_controller_chip_mm2": 0.11151,
        "global_lut_and_control_mm2": 0.0,
        "provenance": {
            "calibrated_chip_mm2": "paper",
            "calibrated_tile_mm2": "paper",
            "existing_bpu_per_tile_mm2": "paper",
            "mx_controller_chip_mm2": (
                "post-synthesis optimized EFAC area 0.11151 mm2 (user-supplied "
                "2026-07-24); replaces the 16 per-tile BPUs (0.2176 mm2 total)"
            ),
            "global_lut_and_control_mm2": "uncharacterized lower bound; sweep with synthesis result",
        },
    },
    # Datapath preset selects the compute datapath under comparison while all
    # other variables (array size, block size, mapping, movement accounting)
    # stay fixed.  Fields left as None inherit the preset value; see
    # absmx_simulator/datapaths.py.
    "datapath": {
        "preset": "absmx",
        "macro_energy_fj": None,
        "macro_clocks_per_digit": None,
        "enable_admission": None,
        "adc_skip_saving_fj_per_block": None,
        "charge_controller": None,
    },
    "sc_energy_by_stream_length": {},
    "incremental_energy": {},
    "energy": {
        "chip_sram_rw_fj_per_bit": 150.0,
        "tile_reg_write_fj_per_bit": 0.0,
        "macro_baseline_fj": 37450.0,
        "adc_skip_saving_fj_per_block": 1400.0,
        "hybrid_adder_fj_per_tile_invocation": 2134.0,
        "mx_controller_fj_per_chip_wave": 158010.0,
        "numeric_weight_update_fj_per_window": 3263616.0,
        "numeric_input_update_fj_per_vector": 50994.0,
        "hbm_pj_per_bit": 0.0,
        "chip_leakage_power_w": 0.0,
        "provenance": {
            "chip_sram_rw_fj_per_bit": (
                "user decision 2026-07-24: aggregated full on-chip movement chain "
                "(chip buffer -> tile -> macro) at 150 fJ/bit, matching the original "
                "paper decode reproduction; per-hop physical split not evidenced"
            ),
            "tile_reg_write_fj_per_bit": (
                "folded into the aggregated 150 fJ/bit chain; kept at 0 to avoid "
                "double counting"
            ),
            "macro_baseline_fj": (
                "user-confirmed 2026-07-24: 37.45 pJ per 32x16 MVM (derived from "
                "absMX macro EE 27.34 TOPS/W, Table II, with 1024 OPs per MVM)"
            ),
            "adc_skip_saving_fj_per_block": (
                "user-supplied circuit value 2026-07-24: each skipped 32-element "
                "bank inside an invoked macro refunds its per-bank ADC energy, "
                "1.4 pJ per 32x16 invocation"
            ),
            "hybrid_adder_fj_per_tile_invocation": "user-supplied hybrid-adder energy: 2.134 pJ",
            "mx_controller_fj_per_chip_wave": (
                "post-synthesis optimized average energy per chip-shared "
                "controller wave: 158.01 pJ (user-supplied 2026-07-24); "
                "charged once per 4x4-tile parallel execution wave"
            ),
            "numeric_weight_update_fj_per_window": (
                "user-confirmed 2026-07-24: per resident 1024x64 window, "
                "accumulating the offset-binary bias-correction weight sums "
                "(64 channels x ~1024 byte adds) = 64 x 50,994 fJ; compute "
                "energy, no overlap with the 150 fJ/bit movement chain"
            ),
            "numeric_input_update_fj_per_vector": (
                "user-confirmed 2026-07-24: per input vector, accumulating the "
                "offset-binary bias-correction input sum (~1024 byte adds)"
            ),
            "hbm_pj_per_bit": (
                "user decision 2026-07-24: external LPDDR inbound transfer energy "
                "is excluded from on-chip accounting"
            ),
            "chip_leakage_power_w": "excluded lower bound; supply post-layout/PVT value",
        },
    },
    "calibration": {
        "enabled": False,
        "method": "phase_core_energy_scale",
        "reference_precision_bits": 8,
        "reference_digit_bits": 4,
        "phase_tops_per_w": {"prefill": 21.50, "decode": 1.45},
        "provenance": {
            "prefill": "absMX paper Table V: GEMM EE 21.50 TOPS/W",
            "decode": "absMX paper Table V: GEMV EE 1.45 TOPS/W",
            "method": (
                "historical reference only; disabled for direct estimation from the "
                "new controller/adder action energies"
            ),
        },
    },
    "dataflow": {
        "input_bits": 8,
        "weight_bits": 8,
        "output_bits": 16,
        "scale_bits": 8,
        "include_mx_scale_bits": True,
        "padded_tile_traffic": False,
        "chip_traffic_model": "resident",
        "weight_reuse_across_m": True,
        "chip_input_multiplier": 1.0,
        "chip_weight_multiplier": 1.0,
        "chip_output_multiplier": 1.0,
        "tile_input_multiplier": 1.0,
        "tile_weight_multiplier": 1.0,
        "tile_output_multiplier": 1.0,
        "pack_retained_activation_bits": True,
        "weight_prune_efficiency": {"prefill": 0.0, "decode": 1.0},
        "prune_hbm_traffic": True,
    },
    "latency": {
        "model": "paper_phase",
        "prefill_phase_overhead_clocks": 0.0,
        "decode_phase_overhead_clocks": 21.0,
        "legacy_clocks_per_tile": 47.0,
    },
    "policy": {
        "trace_csv": None,
        "default_modes": [
            {"precision_bits": 8, "digit_bits": 4, "fraction": 1.0},
        ],
        "overrides": {},
        "importance_rules": [
            {"min_exponent_gap": 7, "precision_bits": 0, "digit_bits": 4},
            {"min_exponent_gap": 0, "precision_bits": 8, "digit_bits": 4},
        ],
        # One 1024x64 absMX matrix tile contains 32 input MX blocks per
        # output channel.  Decisions are made independently per output.
        "group_size_blocks": 32,
        # "threshold": legacy fixed exponent-gap rule via importance_rules.
        # "budget": greedy cumulative-error admission; reject from the
        # largest gap while sum(2^-gap) <= error_budget per output.
        "admission_rule": "threshold",
        "error_budget": 0.015625,
    },
    "accuracy": {
        "model_dir": None,
        "text_file": None,
        "max_samples": 1,
        "max_length": 64,
        "device": "auto",
        "dtype": "auto",
        "seed": 7,
        "scope": "ffn",
        "policy_mode": "default_precision",
        "quantize_weights": True,
        "weight_encoding": "e8m0",
        "adc_numeric_model": "per_digit_fixed6",
        "inject_fixed_adc_error": False,
        "weight_importance_reduction": "none",
        "run_baseline": True,
        # Row-chunked execution of the exact per-digit path: number of
        # activation vectors (tokens) processed per slice.  Bounds peak
        # memory of the [vector, output, block] tensors; reduce on OOM.
        "vector_chunk": 64,
    },
    # Zero-shot downstream multiple-choice tasks scored by log-likelihood.
    # tasks maps a task name to a local JSON/JSONL file; max_items = 0 means
    # use every item in the file.
    "downstream": {
        "tasks": {},
        "max_items": 0,
        "max_length": 1024,
        "run_baseline": True,
    },
    "cnn": {
        "model": "resnet18",
        "weights_path": None,
        "data_dir": None,
        "max_images": 20,
        "batch_size": 2,
        "num_workers": 0,
        "device": "auto",
        "dtype": "float32",
        "seed": 7,
        "include_format_only": True,
        "max_partial_elements": 8_000_000,
    },
}


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _resolve_path(value: Any, base_dir: Path) -> Any:
    if value in (None, ""):
        return value
    path = Path(str(value)).expanduser()
    return str(path if path.is_absolute() else (base_dir / path).resolve())


def _validate_modes(modes: Iterable[Dict[str, Any]], label: str) -> None:
    modes = list(modes)
    if not modes:
        raise ValueError(f"{label} must contain at least one mode")
    total = 0.0
    for mode in modes:
        precision = int(mode["precision_bits"])
        digit = int(mode.get("digit_bits", 4))
        fraction = float(mode.get("fraction", 0.0))
        if precision not in {0, 8}:
            raise ValueError(
                f"{label}: admission-only policy requires precision_bits to be 0 or 8"
            )
        if digit != 4:
            raise ValueError(
                f"{label}: radix selection was removed; digit_bits must be fixed at 4"
            )
        if fraction < 0.0:
            raise ValueError(f"{label}: fractions must be non-negative")
        total += fraction
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"{label}: fractions sum to {total}, expected 1.0")


def validate_config(config: Dict[str, Any]) -> None:
    workload = config["workload"]
    if workload["mode"] not in {"prefill", "decode", "both"}:
        raise ValueError("workload.mode must be prefill, decode, or both")
    if workload["scope"] not in {"ffn", "all", "ffn_attention", "model_matmuls"}:
        raise ValueError("workload.scope must be ffn, all, ffn_attention, or model_matmuls")
    validate_attention(config)
    if config["dataflow"]["chip_traffic_model"] not in {"logical", "tile", "resident"}:
        raise ValueError("dataflow.chip_traffic_model must be logical, tile, or resident")
    if config["latency"]["model"] not in {"paper_phase", "legacy47"}:
        raise ValueError("latency.model must be paper_phase or legacy47")
    if config["accuracy"]["policy_mode"] not in {"default_precision", "importance_rules"}:
        raise ValueError("accuracy.policy_mode must be default_precision or importance_rules")
    if config["accuracy"]["adc_numeric_model"] not in {"format_only", "per_digit_fixed6"}:
        raise ValueError("accuracy.adc_numeric_model must be format_only or per_digit_fixed6")
    if config["accuracy"]["weight_encoding"] not in {"e8m0", "full_swing_exact"}:
        raise ValueError("accuracy.weight_encoding must be e8m0 or full_swing_exact")
    reduction = str(config["accuracy"]["weight_importance_reduction"])
    if not (
        reduction in {"none", "max", "mean"}
        or (
            reduction.startswith("p")
            and reduction[1:].replace(".", "", 1).isdigit()
            and 0.0 <= float(reduction[1:]) <= 100.0
        )
    ):
        raise ValueError(
            "accuracy.weight_importance_reduction must be none, max, mean, or pXX"
        )
    if int(config["policy"]["group_size_blocks"]) <= 0:
        raise ValueError("policy.group_size_blocks must be positive")
    if str(config["policy"]["admission_rule"]) not in {"threshold", "budget"}:
        raise ValueError("policy.admission_rule must be threshold or budget")
    # Datapath fields may still be None here when a caller validates a raw
    # DEFAULT_CONFIG; apply_datapath_preset resolves them.
    clocks = config["datapath"]["macro_clocks_per_digit"]
    if clocks is not None and float(clocks) <= 0.0:
        raise ValueError("datapath.macro_clocks_per_digit must be positive")
    macro_energy = config["datapath"]["macro_energy_fj"]
    if macro_energy is not None and float(macro_energy) < 0.0:
        raise ValueError("datapath.macro_energy_fj must be non-negative")
    stream_energy = config["sc_energy_by_stream_length"]
    if not isinstance(stream_energy, dict):
        raise ValueError("sc_energy_by_stream_length must be a mapping")
    fields = {"macro_baseline_fj", "adc_skip_saving_fj_per_block",
              "hybrid_adder_fj_per_tile_invocation", "provenance"}
    for length, entry in stream_energy.items():
        if type(length) is not int or length <= 0 or length == 7:
            raise ValueError("SC energy entries require an integer stream length other than 7")
        if not isinstance(entry, dict) or entry.keys() != fields:
            raise ValueError(f"SC energy entry {length} must provide {sorted(fields)}")
        for field in fields - {"provenance"}:
            value = entry[field]
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"SC energy entry {length}: {field} must be finite and positive")
        if not isinstance(entry["provenance"], str) or not entry["provenance"].strip():
            raise ValueError(f"SC energy entry {length} requires a source in provenance")
        if entry["adc_skip_saving_fj_per_block"] * config["hardware"]["adcs_per_macro"] > entry["macro_baseline_fj"]:
            raise ValueError(f"SC energy entry {length}: bank refunds exceed macro energy")
    incremental = config["incremental_energy"]
    intermediate_fields = fields | {"macro_clocks_per_digit"}
    if not isinstance(incremental, dict) or incremental.keys() - {"efac", "hybrid"}:
        raise ValueError("incremental_energy accepts profiles named efac and hybrid")
    for stage, profile in incremental.items():
        if not isinstance(profile, dict) or profile.keys() != intermediate_fields:
            raise ValueError(f"incremental_energy.{stage} requires {sorted(intermediate_fields)}")
        for field in intermediate_fields - {"provenance"}:
            value = profile[field]
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"incremental_energy.{stage}.{field} must be finite and positive")
        if not isinstance(profile["provenance"], str) or not profile["provenance"].strip():
            raise ValueError(f"incremental_energy.{stage} requires calibration provenance")
        if profile["adc_skip_saving_fj_per_block"] * config["hardware"]["adcs_per_macro"] > profile["macro_baseline_fj"]:
            raise ValueError(f"incremental_energy.{stage}: bank refunds exceed macro energy")
    if not (0.0 <= float(config["policy"]["error_budget"]) < 1.0):
        raise ValueError(
            "policy.error_budget must be in [0, 1); the dominant block "
            "(gap 0, weight 1) must never be rejectable"
        )
    if int(config["accuracy"]["vector_chunk"]) <= 0:
        raise ValueError("accuracy.vector_chunk must be positive")
    if config["cnn"]["model"] != "resnet18":
        raise ValueError("cnn.model currently supports resnet18")
    if int(config["cnn"]["max_images"]) <= 0 or int(config["cnn"]["batch_size"]) <= 0:
        raise ValueError("cnn.max_images and cnn.batch_size must be positive")
    if config["fixed_adc_model"]["input_mapping"] not in {"full_scale", "raw_4bit_reference"}:
        raise ValueError("fixed_adc_model.input_mapping must be full_scale or raw_4bit_reference")
    if config["fixed_adc_model"]["nonideality_model"] not in {"none", "existing_probabilistic"}:
        raise ValueError("fixed_adc_model.nonideality_model must be none or existing_probabilistic")
    if config["fixed_adc_model"]["transfer_model"] not in {"paper_sndr_surrogate", "fixed_range_quantizer", "ideal"}:
        raise ValueError(
            "fixed_adc_model.transfer_model must be paper_sndr_surrogate, "
            "fixed_range_quantizer, or ideal"
        )
    if config["fixed_adc_model"]["transfer_model"] == "paper_sndr_surrogate" and (
        bool(config["accuracy"]["inject_fixed_adc_error"])
        or config["fixed_adc_model"]["nonideality_model"] == "existing_probabilistic"
    ):
        raise ValueError(
            "Double ADC-error injection: paper_sndr_surrogate already embodies "
            "the measured 37 dB conversion fidelity; stacking the legacy "
            "probabilistic code-error model collapses SQNR to ~17.5 dB and is "
            "forbidden (2026-07-24 review finding). Disable "
            "accuracy.inject_fixed_adc_error or switch transfer_model."
        )
    if float(config["fixed_adc_model"]["mbs_sigma_full_scale_fraction"]) < 0.0:
        raise ValueError("fixed_adc_model.mbs_sigma_full_scale_fraction must be non-negative")
    if int(config["fixed_adc_model"]["sc_stream_length"]) <= 0:
        raise ValueError("fixed_adc_model.sc_stream_length must be positive")
    if not (1 <= int(config["fixed_adc_model"]["sc_field_bits"]) < int(config["hardware"]["fixed_adc_bits"])):
        raise ValueError("fixed_adc_model.sc_field_bits must be in [1, fixed_adc_bits)")
    if float(config["fixed_adc_model"]["paper_sndr_db"]) <= 0:
        raise ValueError("fixed_adc_model.paper_sndr_db must be positive")
    if not (0.0 < float(config["fixed_adc_model"]["full_scale_fraction"]) <= 1.0):
        raise ValueError("fixed_adc_model.full_scale_fraction must be in (0, 1]")
    if type(config["fixed_adc_model"]["attention_hardware_errors"]) is not bool:
        raise ValueError("fixed_adc_model.attention_hardware_errors must be a boolean")
    attention = config["fixed_adc_model"]["attention_calibration"]
    if not isinstance(attention, dict) or attention.keys() - {"qk", "pv"}:
        raise ValueError("fixed_adc_model.attention_calibration accepts qk and pv profiles")
    calibration_fields = {"provenance", "full_scale_fraction", "paper_sndr_db",
                          "mbs_sigma_full_scale_fraction"}
    for kind, profile in attention.items():
        label = f"fixed_adc_model.attention_calibration.{kind}"
        if not isinstance(profile, dict) or profile.keys() - calibration_fields or len(profile) < 2:
            raise ValueError(f"{label} requires one or more supported ADC calibration fields and provenance")
        source = profile.get("provenance")
        if not isinstance(source, str) or not source.strip():
            raise ValueError(f"{label} requires calibration provenance")
        for field in profile.keys() - {"provenance"}:
            value = profile[field]
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{label}.{field} must be finite and nonnegative")
        if not 0 < profile.get("full_scale_fraction", 1) <= 1 or profile.get("paper_sndr_db", 1) <= 0:
            raise ValueError(f"{label} requires full_scale_fraction in (0, 1] and positive SNDR")
    if config["calibration"]["method"] != "phase_core_energy_scale":
        raise ValueError("calibration.method must be phase_core_energy_scale")
    if bool(config["calibration"]["enabled"]):
        for phase in ("prefill", "decode"):
            if float(config["calibration"]["phase_tops_per_w"][phase]) <= 0:
                raise ValueError(f"calibration.phase_tops_per_w.{phase} must be positive")
    for field in (
        "chip_sram_rw_fj_per_bit",
        "tile_reg_write_fj_per_bit",
        "macro_baseline_fj",
        "adc_skip_saving_fj_per_block",
        "hybrid_adder_fj_per_tile_invocation",
        "mx_controller_fj_per_chip_wave",
        "numeric_weight_update_fj_per_window",
        "numeric_input_update_fj_per_vector",
        "hbm_pj_per_bit",
        "chip_leakage_power_w",
    ):
        if float(config["energy"][field]) < 0.0:
            raise ValueError(f"energy.{field} must be non-negative")
    _validate_modes(config["policy"]["default_modes"], "policy.default_modes")
    for name, modes in config["policy"].get("overrides", {}).items():
        _validate_modes(modes, f"policy.overrides.{name}")
    if int(config["hardware"]["fixed_adc_conversion_clocks"]) != 10:
        raise ValueError(
            "This simulator intentionally fixes the original SC-ADC at 10 conversion clocks; "
            "adaptive ADC is outside the requested design scope."
        )


def load_config(path: str | Path) -> Dict[str, Any]:
    path = Path(path).resolve()
    with path.open("r", encoding="utf-8") as handle:
        user = yaml.safe_load(handle) or {}
    config = _deep_merge(DEFAULT_CONFIG, user)
    config["_config_path"] = str(path)
    config["_config_dir"] = str(path.parent)
    # Resolve the datapath preset before validation so energy/policy fields
    # reflect the selected baseline (absMX / a-MX / b-MX / Cambricon-CIM).
    from .datapaths import apply_preset as _apply_datapath_preset

    _apply_datapath_preset(config)
    config["policy"]["trace_csv"] = _resolve_path(config["policy"].get("trace_csv"), path.parent)
    config["accuracy"]["model_dir"] = _resolve_path(config["accuracy"].get("model_dir"), path.parent)
    config["accuracy"]["text_file"] = _resolve_path(config["accuracy"].get("text_file"), path.parent)
    config["cnn"]["weights_path"] = _resolve_path(config["cnn"].get("weights_path"), path.parent)
    config["cnn"]["data_dir"] = _resolve_path(config["cnn"].get("data_dir"), path.parent)
    validate_config(config)
    return config


def get_dotted(config: Dict[str, Any], dotted: str) -> Any:
    node: Any = config
    for part in dotted.split("."):
        node = node[part]
    return node


def set_dotted(config: Dict[str, Any], dotted: str, value: Any) -> None:
    parts = dotted.split(".")
    node = config
    for part in parts[:-1]:
        if part not in node or not isinstance(node[part], dict):
            raise KeyError(f"Cannot set unknown configuration path: {dotted}")
        node = node[part]
    if parts[-1] not in node:
        raise KeyError(f"Cannot set unknown configuration path: {dotted}")
    node[parts[-1]] = value
