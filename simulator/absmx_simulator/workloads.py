"""Workload construction using the calibrated legacy absMX model."""

from __future__ import annotations

from typing import Any, Dict, List

from absmx_power_model import (
    DataflowConfig,
    HardwareConfig,
    MatmulWorkload,
    OPT_CONFIGS,
    build_decode_workloads,
    build_ffn_decode_workloads,
    build_ffn_prefill_workloads,
    build_prefill_workloads,
)

from .attention import build_cim_attention


def hardware_config(config: Dict[str, Any]) -> HardwareConfig:
    hw = config["hardware"]
    return HardwareConfig(
        tile_k=int(hw["tile_k"]),
        tile_n=int(hw["tile_n"]),
        macros_per_tile=int(hw["macros_per_tile"]),
        chip_tiles=int(hw["chip_tiles"]),
        resident_k=int(hw["resident_k"]),
        resident_n=int(hw["resident_n"]),
        cycles_per_tile_invocation=int(config["latency"]["legacy_clocks_per_tile"]),
        frequency_hz=float(hw["frequency_hz"]),
    )


def dataflow_config(config: Dict[str, Any]) -> DataflowConfig:
    data = config["dataflow"]
    return DataflowConfig(
        input_bits=int(data["input_bits"]),
        weight_bits=int(data["weight_bits"]),
        output_bits=int(data["output_bits"]),
        scale_bits=int(data["scale_bits"]),
        mx_block_size=int(config["hardware"]["mx_block_size"]),
        include_mx_scale_bits=bool(data["include_mx_scale_bits"]),
        padded_tile_traffic=bool(data["padded_tile_traffic"]),
        chip_input_multiplier=float(data["chip_input_multiplier"]),
        chip_weight_multiplier=float(data["chip_weight_multiplier"]),
        chip_output_multiplier=float(data["chip_output_multiplier"]),
        tile_input_multiplier=float(data["tile_input_multiplier"]),
        tile_weight_multiplier=float(data["tile_weight_multiplier"]),
        tile_output_multiplier=float(data["tile_output_multiplier"]),
        chip_traffic_model=str(data["chip_traffic_model"]),
        weight_reuse_across_m=bool(data["weight_reuse_across_m"]),
    )


def model_geometry(config: Dict[str, Any]):
    work = config["workload"]
    model_name = str(work["model"]).lower()
    if model_name not in OPT_CONFIGS:
        raise KeyError(f"Unknown model {model_name}; available: {sorted(OPT_CONFIGS)}")
    return OPT_CONFIGS[model_name]


def _model_projections(model, phase, work):
    batch = work["batch_size"]
    decode = phase == "decode"
    vectors = work["generated_tokens"] if decode else work["seq_len"]
    hidden = model.hidden_size
    embedding = model.embedding_dim or hidden
    repeats = vectors if decode else 1
    input_rows = batch if decode else batch * vectors
    # Only the last prefill position emits logits in a generation request.
    yield MatmulWorkload(f"{phase}_lm_head", batch, embedding, model.vocab_size,
                         repeats, "lm_head", serial_rounds=repeats)
    if embedding != hidden:
        yield MatmulWorkload(f"{phase}_project_in", input_rows, embedding, hidden,
                             repeats, "project_in", serial_rounds=repeats)
        # Hugging Face applies project_out to all positions of the base model.
        yield MatmulWorkload(f"{phase}_project_out", input_rows, hidden, embedding,
                             repeats, "project_out", serial_rounds=repeats)


def build(config: Dict[str, Any]) -> List[MatmulWorkload]:
    work = config["workload"]
    opt = model_geometry(config)
    mode = work["mode"]
    scope = work["scope"]
    result: List[MatmulWorkload] = []
    if scope in {"ffn", "ffn_attention", "model_matmuls"}:
        if mode in {"prefill", "both"}:
            result.extend(build_ffn_prefill_workloads(opt, int(work["seq_len"]), int(work["batch_size"])))
            if scope != "ffn":
                result.extend(build_cim_attention(opt, "prefill", work))
            if scope == "model_matmuls":
                result.extend(_model_projections(opt, "prefill", work))
        if mode in {"decode", "both"} and int(work["generated_tokens"]):
            result.extend(
                build_ffn_decode_workloads(opt, int(work["generated_tokens"]), int(work["batch_size"]))
            )
            if scope != "ffn":
                result.extend(build_cim_attention(opt, "decode", work))
            if scope == "model_matmuls":
                result.extend(_model_projections(opt, "decode", work))
        return result

    if mode in {"prefill", "both"}:
        result.extend(
            build_prefill_workloads(
                opt,
                int(work["seq_len"]),
                int(work["batch_size"]),
                bool(work["include_attention"]),
                bool(work["include_lm_head"]),
            )
        )
    if mode in {"decode", "both"}:
        result.extend(
            build_decode_workloads(
                opt,
                int(work["context_len"]),
                int(work["generated_tokens"]),
                int(work["batch_size"]),
                bool(work["include_attention"]),
                bool(work["include_lm_head"]),
            )
        )
    return result

