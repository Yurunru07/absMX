#!/usr/bin/env python3
"""Architecture-level power model for absMX OPT inference.

The model is intentionally parameterized. The default energy numbers come from
the user's current circuit estimates:

* SRAM read/write energy at chip-buffer/CIM-SRAM level: 30.9425 fJ/bit
* Tile-buffer register write energy: 3.587 fJ/bit
* One CIM macro computation: 82664.7 fJ
* Other per-tile modules per tile computation: 79628 fJ
* Numeric update for one resident weight window: 64 * 50994 fJ
* Numeric update for one resident input vector: 50994 fJ

HBM energy is excluded. On-chip SRAM/register traffic is included.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional


FJ_TO_J = 1e-15


@dataclass(frozen=True)
class OPTConfig:
    name: str
    hidden_size: int
    ffn_dim: int
    num_layers: int
    num_heads: int
    vocab_size: int = 50272
    # Qwen3-style SwiGLU FFN has gate_proj and up_proj (both h->f) plus
    # down_proj (f->h); OPT-style FFN has only fc1 (h->f) and fc2 (f->h).
    gated_ffn: bool = False
    kv_heads: int | None = None
    attention_head_dim: int | None = None
    embedding_dim: int | None = None

    @property
    def head_dim(self) -> int:
        return self.attention_head_dim or self.hidden_size // self.num_heads

    @property
    def num_kv_heads(self) -> int:
        return self.kv_heads or self.num_heads


OPT_CONFIGS: Dict[str, OPTConfig] = {
    "opt-125m": OPTConfig("opt-125m", hidden_size=768, ffn_dim=3072, num_layers=12, num_heads=12),
    "opt-350m": OPTConfig("opt-350m", hidden_size=1024, ffn_dim=4096, num_layers=24, num_heads=16,
                         embedding_dim=512),
    "opt-1.3b": OPTConfig("opt-1.3b", hidden_size=2048, ffn_dim=8192, num_layers=24, num_heads=32),
    "opt-2.7b": OPTConfig("opt-2.7b", hidden_size=2560, ffn_dim=10240, num_layers=32, num_heads=32),
    "qwen3-0.6b": OPTConfig(
        "qwen3-0.6b", hidden_size=1024, ffn_dim=3072, num_layers=28,
        num_heads=16, vocab_size=151936, gated_ffn=True, kv_heads=8, attention_head_dim=128,
    ),
    # Qwen3 dense variants (values from the published model configs; verify
    # against the local snapshot's config.json before final numbers).
    "qwen3-4b": OPTConfig(
        "qwen3-4b", hidden_size=2560, ffn_dim=9728, num_layers=36,
        num_heads=32, vocab_size=151936, gated_ffn=True, kv_heads=8, attention_head_dim=128,
    ),
    "qwen3-8b": OPTConfig(
        "qwen3-8b", hidden_size=4096, ffn_dim=12288, num_layers=36,
        num_heads=32, vocab_size=151936, gated_ffn=True, kv_heads=8, attention_head_dim=128,
    ),
    "qwen3-32b": OPTConfig(
        "qwen3-32b", hidden_size=5120, ffn_dim=25600, num_layers=64,
        num_heads=64, vocab_size=151936, gated_ffn=True, kv_heads=8, attention_head_dim=128,
    ),
}


@dataclass
class HardwareConfig:
    """absMX mapping and latency parameters."""

    tile_k: int = 256
    tile_n: int = 16
    macros_per_tile: int = 8
    chip_tiles: int = 16
    resident_k: int = 1024
    resident_n: int = 64
    cycles_per_tile_invocation: int = 47
    frequency_hz: float = 1.0e9


@dataclass
class EnergyParams:
    """All energy values are expressed in fJ."""

    chip_sram_rw_per_bit_fj: float = 30.9425
    tile_reg_write_per_bit_fj: float = 3.587
    cim_macro_compute_fj: float = 82664.7
    tile_other_compute_fj: float = 79628.0
    numeric_weight_update_per_window_fj: float = 64 * 50994.0
    numeric_input_update_per_vector_fj: float = 50994.0
    fc1_skip_rate: float = 0.0
    fc2_skip_rate: float = 0.0


@dataclass
class DataflowConfig:
    """Data movement assumptions.

    The chip SRAM energy value is treated as the combined write+read energy for
    a bit entering the chip buffer and being read toward the next on-chip level.
    Set the multipliers to 0 if a tensor is already resident or should be
    ignored in a particular experiment.
    """

    input_bits: int = 8
    weight_bits: int = 8
    output_bits: int = 16
    scale_bits: int = 8
    mx_block_size: int = 32
    include_mx_scale_bits: bool = True
    padded_tile_traffic: bool = False
    chip_input_multiplier: float = 1.0
    chip_weight_multiplier: float = 1.0
    chip_output_multiplier: float = 1.0
    tile_input_multiplier: float = 1.0
    tile_weight_multiplier: float = 1.0
    tile_output_multiplier: float = 1.0
    chip_traffic_model: str = "resident"
    weight_reuse_across_m: bool = True


@dataclass
class MatmulWorkload:
    """A repeated GEMM/MVM workload: (M x K) times (K x N)."""

    name: str
    m: int
    k: int
    n: int
    repetitions: int = 1
    kind: str = "linear"
    active_macs: int | None = None
    serial_rounds: int = 1

    @property
    def useful_macs(self) -> int:
        if self.active_macs is not None:
            return self.active_macs
        return self.repetitions * self.m * self.k * self.n

    @property
    def useful_ops(self) -> int:
        # Use the conventional accelerator metric: 1 MAC = 2 operations.
        return 2 * self.useful_macs


@dataclass
class WorkloadEnergy:
    name: str
    kind: str
    m: int
    k: int
    n: int
    repetitions: int
    useful_macs: int
    useful_ops: int
    tile_invocations: int
    macro_invocations: int
    skipped_macro_invocations: int
    mapped_macs: int
    utilization: float
    chip_sram_bits: int
    chip_input_bits: int
    chip_weight_bits: int
    chip_output_bits: int
    chip_scale_bits: int
    tile_reg_bits: int
    tile_input_bits: int
    tile_weight_bits: int
    tile_output_bits: int
    tile_scale_bits: int
    resident_window_count: int
    weight_update_count: int
    input_update_count: int
    cim_macro_energy_fj: float
    tile_other_energy_fj: float
    chip_sram_energy_fj: float
    tile_reg_energy_fj: float
    numeric_weight_update_energy_fj: float
    numeric_input_update_energy_fj: float

    @property
    def total_energy_fj(self) -> float:
        return (
            self.cim_macro_energy_fj
            + self.tile_other_energy_fj
            + self.chip_sram_energy_fj
            + self.tile_reg_energy_fj
            + self.numeric_weight_update_energy_fj
            + self.numeric_input_update_energy_fj
        )


@dataclass
class Summary:
    model: str
    mode: str
    scope: str
    batch_size: int
    seq_len: int
    context_len: int
    generated_tokens: int
    include_attention: bool
    include_lm_head: bool
    chip_traffic_model: str
    useful_macs: int
    useful_ops: int
    tile_invocations: int
    macro_invocations: int
    skipped_macro_invocations: int
    mapped_macs: int
    avg_utilization: float
    total_energy_fj: float
    total_energy_j: float
    cim_macro_energy_fj: float
    tile_other_energy_fj: float
    chip_sram_energy_fj: float
    tile_reg_energy_fj: float
    weight_update_count: int
    input_update_count: int
    numeric_weight_update_energy_fj: float
    numeric_input_update_energy_fj: float
    estimated_latency_s: float
    average_power_w: float
    effective_tops_per_w: float


def ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def mx_scale_count(elements: int, cfg: DataflowConfig) -> int:
    if not cfg.include_mx_scale_bits or elements <= 0:
        return 0
    return ceil_div(elements, cfg.mx_block_size)


def logical_chip_bits(workload: MatmulWorkload, cfg: DataflowConfig) -> int:
    """Logical tensor traffic through the chip SRAM/buffer hierarchy."""

    input_elements = workload.repetitions * workload.m * workload.k
    weight_elements = workload.repetitions * workload.k * workload.n
    output_elements = workload.repetitions * workload.m * workload.n

    input_bits = int(cfg.chip_input_multiplier * input_elements * cfg.input_bits)
    weight_bits = int(cfg.chip_weight_multiplier * weight_elements * cfg.weight_bits)
    output_bits = int(cfg.chip_output_multiplier * output_elements * cfg.output_bits)

    scale_bits = cfg.scale_bits * (
        mx_scale_count(input_elements, cfg)
        + mx_scale_count(weight_elements, cfg)
        + mx_scale_count(output_elements, cfg)
    )

    return input_bits + weight_bits + output_bits + scale_bits


def logical_chip_bit_components(workload: MatmulWorkload, cfg: DataflowConfig) -> Dict[str, int]:
    input_elements = workload.repetitions * workload.m * workload.k
    weight_elements = workload.repetitions * workload.k * workload.n
    output_elements = workload.repetitions * workload.m * workload.n
    scale_bits = cfg.scale_bits * (
        mx_scale_count(input_elements, cfg)
        + mx_scale_count(weight_elements, cfg)
        + mx_scale_count(output_elements, cfg)
    )
    return {
        "input": int(cfg.chip_input_multiplier * input_elements * cfg.input_bits),
        "weight": int(cfg.chip_weight_multiplier * weight_elements * cfg.weight_bits),
        "output": int(cfg.chip_output_multiplier * output_elements * cfg.output_bits),
        "scale": int(scale_bits),
    }


def mapped_bit_components(
    workload: MatmulWorkload,
    hw: HardwareConfig,
    cfg: DataflowConfig,
    level: str,
) -> Dict[str, int]:
    """Bits transferred at tile/CIM use granularity.

    Weights can be reused across the M dimension. This matches the corrected
    interpretation that macro/tile compute energy is for an MVM with unchanged
    weights, so weight movement is not charged once per input vector unless the
    reuse switch is disabled.
    """

    k_tiles = ceil_div(workload.k, hw.tile_k)
    n_tiles = ceil_div(workload.n, hw.tile_n)

    if cfg.padded_tile_traffic:
        k_eff = k_tiles * hw.tile_k
        n_eff = n_tiles * hw.tile_n
    else:
        k_eff = workload.k
        n_eff = workload.n

    reps = workload.repetitions
    m = workload.m

    input_bits = reps * m * n_tiles * k_eff * cfg.input_bits
    if cfg.weight_reuse_across_m:
        weight_bits = reps * k_eff * n_eff * cfg.weight_bits
    else:
        weight_bits = reps * m * k_eff * n_eff * cfg.weight_bits
    output_bits = reps * m * k_tiles * n_eff * cfg.output_bits

    scale_bits = 0
    if cfg.include_mx_scale_bits:
        input_scale_count = 0
        weight_scale_count = 0
        output_scale_count = 0
        for k0 in range(0, workload.k, hw.tile_k):
            real_k = min(hw.tile_k, workload.k - k0)
            k_len = hw.tile_k if cfg.padded_tile_traffic else real_k
            for n0 in range(0, workload.n, hw.tile_n):
                real_n = min(hw.tile_n, workload.n - n0)
                n_len = hw.tile_n if cfg.padded_tile_traffic else real_n
                input_scale_count += mx_scale_count(k_len, cfg)
                weight_scale_count += mx_scale_count(k_len * n_len, cfg)
                output_scale_count += mx_scale_count(n_len, cfg)

        scale_bits = cfg.scale_bits * (
            reps * m * input_scale_count
            + reps * (1 if cfg.weight_reuse_across_m else m) * weight_scale_count
            + reps * m * output_scale_count
        )

    if level == "chip":
        input_bits = int(cfg.chip_input_multiplier * input_bits)
        weight_bits = int(cfg.chip_weight_multiplier * weight_bits)
        output_bits = int(cfg.chip_output_multiplier * output_bits)
    elif level == "tile":
        input_bits = int(cfg.tile_input_multiplier * input_bits)
        weight_bits = int(cfg.tile_weight_multiplier * weight_bits)
        output_bits = int(cfg.tile_output_multiplier * output_bits)
    else:
        raise ValueError(f"Unsupported traffic level: {level}")

    return {
        "input": input_bits,
        "weight": weight_bits,
        "output": output_bits,
        "scale": int(scale_bits),
    }


def resident_bit_components(
    workload: MatmulWorkload,
    hw: HardwareConfig,
    cfg: DataflowConfig,
) -> Dict[str, int]:
    """Bits transferred at the 4x4-tile resident matrix-window granularity.

    For the paper's default 4x4 tile organization, one resident window stores a
    1024x64 MXINT8 matrix. This is the right granularity for modeling that the
    chip cannot hold an entire OPT FFN matrix, but can reuse one loaded window
    across all M input vectors during prefill.
    """

    k_tiles = ceil_div(workload.k, hw.resident_k)
    n_tiles = ceil_div(workload.n, hw.resident_n)

    if cfg.padded_tile_traffic:
        k_eff = k_tiles * hw.resident_k
        n_eff = n_tiles * hw.resident_n
    else:
        k_eff = workload.k
        n_eff = workload.n

    reps = workload.repetitions
    m = workload.m

    input_bits = reps * m * n_tiles * k_eff * cfg.input_bits
    if cfg.weight_reuse_across_m:
        weight_bits = reps * k_eff * n_eff * cfg.weight_bits
    else:
        weight_bits = reps * m * k_eff * n_eff * cfg.weight_bits
    output_bits = reps * m * k_tiles * n_eff * cfg.output_bits

    scale_bits = 0
    if cfg.include_mx_scale_bits:
        input_scale_count = 0
        weight_scale_count = 0
        output_scale_count = 0
        for k0 in range(0, workload.k, hw.resident_k):
            real_k = min(hw.resident_k, workload.k - k0)
            k_len = hw.resident_k if cfg.padded_tile_traffic else real_k
            for n0 in range(0, workload.n, hw.resident_n):
                real_n = min(hw.resident_n, workload.n - n0)
                n_len = hw.resident_n if cfg.padded_tile_traffic else real_n
                input_scale_count += mx_scale_count(k_len, cfg)
                weight_scale_count += mx_scale_count(k_len * n_len, cfg)
                output_scale_count += mx_scale_count(n_len, cfg)

        scale_bits = cfg.scale_bits * (
            reps * m * input_scale_count
            + reps * (1 if cfg.weight_reuse_across_m else m) * weight_scale_count
            + reps * m * output_scale_count
        )

    return {
        "input": int(cfg.chip_input_multiplier * input_bits),
        "weight": int(cfg.chip_weight_multiplier * weight_bits),
        "output": int(cfg.chip_output_multiplier * output_bits),
        "scale": int(scale_bits),
    }


def resident_window_count(workload: MatmulWorkload, hw: HardwareConfig) -> int:
    """Number of 1024x64-equivalent chip-resident weight windows."""

    return ceil_div(workload.k, hw.resident_k) * ceil_div(workload.n, hw.resident_n)


def numeric_update_counts(workload: MatmulWorkload, hw: HardwareConfig) -> Dict[str, int]:
    """Chip-level numeric update events at resident-window granularity."""

    windows = resident_window_count(workload, hw)
    weight_updates = workload.repetitions * windows
    input_updates = workload.repetitions * workload.m * windows
    return {
        "windows": windows,
        "weight": weight_updates,
        "input": input_updates,
    }


def tile_reg_bits(workload: MatmulWorkload, hw: HardwareConfig, cfg: DataflowConfig) -> int:
    """Estimate bits written into tile-level register buffers.

    Each tile invocation computes one output row over a K chunk and an N chunk.
    By default edge tiles use their real K/N lengths. If padded_tile_traffic is
    true, every tile invocation pays for the full 256x16 tile footprint.
    """

    components = mapped_bit_components(workload, hw, cfg, level="tile")
    return sum(components.values())


def tile_invocations(workload: MatmulWorkload, hw: HardwareConfig) -> int:
    return (
        workload.repetitions
        * workload.m
        * ceil_div(workload.k, hw.tile_k)
        * ceil_div(workload.n, hw.tile_n)
    )


def estimate_matmul_energy(
    workload: MatmulWorkload,
    hw: HardwareConfig,
    energy: EnergyParams,
    dataflow: DataflowConfig,
) -> WorkloadEnergy:
    tiles = tile_invocations(workload, hw)
    macros = tiles * hw.macros_per_tile
    if "fc1" in workload.name:
        skip_rate = energy.fc1_skip_rate
    elif "fc2" in workload.name:
        skip_rate = energy.fc2_skip_rate
    else:
        skip_rate = 0.0
    skip_rate = min(max(skip_rate, 0.0), 1.0)
    skipped_macros = int(round(macros * skip_rate))
    active_macros = macros - skipped_macros
    mapped_macs = tiles * hw.tile_k * hw.tile_n
    util = workload.useful_macs / mapped_macs if mapped_macs else 0.0

    if dataflow.chip_traffic_model == "logical":
        chip_components = logical_chip_bit_components(workload, dataflow)
    elif dataflow.chip_traffic_model == "tile":
        chip_components = mapped_bit_components(workload, hw, dataflow, level="chip")
    elif dataflow.chip_traffic_model == "resident":
        chip_components = resident_bit_components(workload, hw, dataflow)
    else:
        raise ValueError(f"Unsupported chip traffic model: {dataflow.chip_traffic_model}")
    tile_components = mapped_bit_components(workload, hw, dataflow, level="tile")
    chip_bits = sum(chip_components.values())
    reg_bits = sum(tile_components.values())
    update_counts = numeric_update_counts(workload, hw)

    return WorkloadEnergy(
        name=workload.name,
        kind=workload.kind,
        m=workload.m,
        k=workload.k,
        n=workload.n,
        repetitions=workload.repetitions,
        useful_macs=workload.useful_macs,
        useful_ops=workload.useful_ops,
        tile_invocations=tiles,
        macro_invocations=macros,
        skipped_macro_invocations=skipped_macros,
        mapped_macs=mapped_macs,
        utilization=util,
        chip_sram_bits=chip_bits,
        chip_input_bits=chip_components["input"],
        chip_weight_bits=chip_components["weight"],
        chip_output_bits=chip_components["output"],
        chip_scale_bits=chip_components["scale"],
        tile_reg_bits=reg_bits,
        tile_input_bits=tile_components["input"],
        tile_weight_bits=tile_components["weight"],
        tile_output_bits=tile_components["output"],
        tile_scale_bits=tile_components["scale"],
        resident_window_count=update_counts["windows"],
        weight_update_count=update_counts["weight"],
        input_update_count=update_counts["input"],
        cim_macro_energy_fj=active_macros * energy.cim_macro_compute_fj,
        tile_other_energy_fj=tiles * energy.tile_other_compute_fj,
        chip_sram_energy_fj=chip_bits * energy.chip_sram_rw_per_bit_fj,
        tile_reg_energy_fj=reg_bits * energy.tile_reg_write_per_bit_fj,
        numeric_weight_update_energy_fj=(
            update_counts["weight"] * energy.numeric_weight_update_per_window_fj
        ),
        numeric_input_update_energy_fj=(
            update_counts["input"] * energy.numeric_input_update_per_vector_fj
        ),
    )


def build_prefill_workloads(
    opt: OPTConfig,
    seq_len: int,
    batch_size: int,
    include_attention: bool,
    include_lm_head: bool,
) -> List[MatmulWorkload]:
    m = seq_len * batch_size
    h = opt.hidden_size
    f = opt.ffn_dim
    layers = opt.num_layers
    workloads = [
        MatmulWorkload("qkv_projection", m=m, k=h, n=3 * h, repetitions=layers, kind="linear"),
        MatmulWorkload("attention_output_projection", m=m, k=h, n=h, repetitions=layers, kind="linear"),
        MatmulWorkload("ffn_fc1", m=m, k=h, n=f, repetitions=layers, kind="linear"),
        MatmulWorkload("ffn_fc2", m=m, k=f, n=h, repetitions=layers, kind="linear"),
    ]

    if include_attention:
        reps = layers * batch_size * opt.num_heads
        workloads.extend(
            [
                MatmulWorkload(
                    "attention_qk",
                    m=seq_len,
                    k=opt.head_dim,
                    n=seq_len,
                    repetitions=reps,
                    kind="attention",
                ),
                MatmulWorkload(
                    "attention_pv",
                    m=seq_len,
                    k=seq_len,
                    n=opt.head_dim,
                    repetitions=reps,
                    kind="attention",
                ),
            ]
        )

    if include_lm_head:
        workloads.append(
            MatmulWorkload(
                "lm_head",
                m=m,
                k=h,
                n=opt.vocab_size,
                repetitions=1,
                kind="lm_head",
            )
        )

    return workloads


def build_ffn_prefill_workloads(opt: OPTConfig, seq_len: int, batch_size: int) -> List[MatmulWorkload]:
    m = seq_len * batch_size
    h = opt.hidden_size
    f = opt.ffn_dim
    layers = opt.num_layers
    if opt.gated_ffn:
        # SwiGLU: gate_proj and up_proj share the h->f shape; down_proj is f->h.
        # gate/up are counted as one h->f GEMM with twice the repetitions so the
        # fc1/fc2 admission-trace patterns keep matching.
        return [
            MatmulWorkload(
                "prefill_ffn_fc1_gemm", m=m, k=h, n=f,
                repetitions=2 * layers, kind="ffn_gemm",
            ),
            MatmulWorkload(
                "prefill_ffn_fc2_gemm", m=m, k=f, n=h,
                repetitions=layers, kind="ffn_gemm",
            ),
        ]
    return [
        MatmulWorkload("prefill_ffn_fc1_gemm", m=m, k=h, n=f, repetitions=layers, kind="ffn_gemm"),
        MatmulWorkload("prefill_ffn_fc2_gemm", m=m, k=f, n=h, repetitions=layers, kind="ffn_gemm"),
    ]


def build_decode_workloads(
    opt: OPTConfig,
    context_len: int,
    generated_tokens: int,
    batch_size: int,
    include_attention: bool,
    include_lm_head: bool,
) -> List[MatmulWorkload]:
    h = opt.hidden_size
    f = opt.ffn_dim
    layers = opt.num_layers
    m = generated_tokens * batch_size

    workloads = [
        MatmulWorkload("qkv_projection", m=m, k=h, n=3 * h, repetitions=layers, kind="linear"),
        MatmulWorkload("attention_output_projection", m=m, k=h, n=h, repetitions=layers, kind="linear"),
        MatmulWorkload("ffn_fc1", m=m, k=h, n=f, repetitions=layers, kind="linear"),
        MatmulWorkload("ffn_fc2", m=m, k=f, n=h, repetitions=layers, kind="linear"),
    ]

    if include_attention:
        for t in range(generated_tokens):
            kv_len = context_len + t + 1
            reps = layers * batch_size * opt.num_heads
            workloads.extend(
                [
                    MatmulWorkload(
                        f"attention_qk_t{t + 1}",
                        m=1,
                        k=opt.head_dim,
                        n=kv_len,
                        repetitions=reps,
                        kind="attention",
                    ),
                    MatmulWorkload(
                        f"attention_pv_t{t + 1}",
                        m=1,
                        k=kv_len,
                        n=opt.head_dim,
                        repetitions=reps,
                        kind="attention",
                    ),
                ]
            )

    if include_lm_head:
        workloads.append(
            MatmulWorkload(
                "lm_head",
                m=generated_tokens * batch_size,
                k=h,
                n=opt.vocab_size,
                repetitions=1,
                kind="lm_head",
            )
        )

    return workloads


def build_ffn_decode_workloads(
    opt: OPTConfig,
    generated_tokens: int,
    batch_size: int,
) -> List[MatmulWorkload]:
    h = opt.hidden_size
    f = opt.ffn_dim
    # Decode FFN is a GEMV per generated token per batch item per layer.
    reps = opt.num_layers * generated_tokens * batch_size
    if opt.gated_ffn:
        # SwiGLU: gate_proj and up_proj are both h->f (counted together via
        # doubled repetitions); down_proj is f->h.
        return [
            MatmulWorkload(
                "decode_ffn_fc1_gemv", m=1, k=h, n=f,
                repetitions=2 * reps, kind="ffn_gemv",
            ),
            MatmulWorkload(
                "decode_ffn_fc2_gemv", m=1, k=f, n=h,
                repetitions=reps, kind="ffn_gemv",
            ),
        ]
    return [
        MatmulWorkload("decode_ffn_fc1_gemv", m=1, k=h, n=f, repetitions=reps, kind="ffn_gemv"),
        MatmulWorkload("decode_ffn_fc2_gemv", m=1, k=f, n=h, repetitions=reps, kind="ffn_gemv"),
    ]


def build_workloads(args: argparse.Namespace, opt: OPTConfig) -> List[MatmulWorkload]:
    workloads: List[MatmulWorkload] = []

    if args.scope == "ffn":
        if args.mode in ("prefill", "both"):
            workloads.extend(build_ffn_prefill_workloads(opt, args.seq_len, args.batch_size))
        if args.mode in ("decode", "both"):
            workloads.extend(build_ffn_decode_workloads(opt, args.generated_tokens, args.batch_size))
        return workloads

    if args.mode in ("prefill", "both"):
        workloads.extend(
            build_prefill_workloads(
                opt,
                seq_len=args.seq_len,
                batch_size=args.batch_size,
                include_attention=args.include_attention,
                include_lm_head=args.include_lm_head,
            )
        )
    if args.mode in ("decode", "both"):
        workloads.extend(
            build_decode_workloads(
                opt,
                context_len=args.context_len,
                generated_tokens=args.generated_tokens,
                batch_size=args.batch_size,
                include_attention=args.include_attention,
                include_lm_head=args.include_lm_head,
            )
        )
    return workloads


def summarize(
    rows: Iterable[WorkloadEnergy],
    args: argparse.Namespace,
    hw: HardwareConfig,
) -> Summary:
    rows = list(rows)
    useful_macs = sum(r.useful_macs for r in rows)
    useful_ops = sum(r.useful_ops for r in rows)
    tile_count = sum(r.tile_invocations for r in rows)
    macro_count = sum(r.macro_invocations for r in rows)
    skipped_macro_count = sum(r.skipped_macro_invocations for r in rows)
    mapped_macs = sum(r.mapped_macs for r in rows)
    total_energy_fj = sum(r.total_energy_fj for r in rows)
    total_energy_j = total_energy_fj * FJ_TO_J
    latency_s = math.ceil(tile_count / hw.chip_tiles) * hw.cycles_per_tile_invocation / hw.frequency_hz
    average_power_w = total_energy_j / latency_s if latency_s > 0 else 0.0
    effective_tops_per_w = (useful_ops / total_energy_j) / 1e12 if total_energy_j > 0 else 0.0

    return Summary(
        model=args.model,
        mode=args.mode,
        scope=args.scope,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        context_len=args.context_len,
        generated_tokens=args.generated_tokens,
        include_attention=args.include_attention,
        include_lm_head=args.include_lm_head,
        chip_traffic_model=args.chip_traffic_model,
        useful_macs=useful_macs,
        useful_ops=useful_ops,
        tile_invocations=tile_count,
        macro_invocations=macro_count,
        skipped_macro_invocations=skipped_macro_count,
        mapped_macs=mapped_macs,
        avg_utilization=useful_macs / mapped_macs if mapped_macs else 0.0,
        total_energy_fj=total_energy_fj,
        total_energy_j=total_energy_j,
        cim_macro_energy_fj=sum(r.cim_macro_energy_fj for r in rows),
        tile_other_energy_fj=sum(r.tile_other_energy_fj for r in rows),
        chip_sram_energy_fj=sum(r.chip_sram_energy_fj for r in rows),
        tile_reg_energy_fj=sum(r.tile_reg_energy_fj for r in rows),
        weight_update_count=sum(r.weight_update_count for r in rows),
        input_update_count=sum(r.input_update_count for r in rows),
        numeric_weight_update_energy_fj=sum(r.numeric_weight_update_energy_fj for r in rows),
        numeric_input_update_energy_fj=sum(r.numeric_input_update_energy_fj for r in rows),
        estimated_latency_s=latency_s,
        average_power_w=average_power_w,
        effective_tops_per_w=effective_tops_per_w,
    )


def fmt_energy_j(value_j: float) -> str:
    if value_j >= 1:
        return f"{value_j:.6g} J"
    if value_j >= 1e-3:
        return f"{value_j * 1e3:.6g} mJ"
    if value_j >= 1e-6:
        return f"{value_j * 1e6:.6g} uJ"
    if value_j >= 1e-9:
        return f"{value_j * 1e9:.6g} nJ"
    return f"{value_j * 1e12:.6g} pJ"


def print_summary(summary: Summary, rows: List[WorkloadEnergy]) -> None:
    print("absMX OPT power model")
    print("=" * 72)
    print(f"Model:                  {summary.model}")
    print(f"Mode:                   {summary.mode}")
    print(f"Scope:                  {summary.scope}")
    print(f"Batch size:             {summary.batch_size}")
    if summary.mode == "prefill":
        print(f"Sequence length:        {summary.seq_len}")
    elif summary.mode == "decode":
        print(f"Context length:         {summary.context_len}")
        print(f"Generated tokens:       {summary.generated_tokens}")
    else:
        print(f"Sequence length:        {summary.seq_len}")
        print(f"Context length:         {summary.context_len}")
        print(f"Generated tokens:       {summary.generated_tokens}")
    if summary.scope == "ffn":
        print("Include attention GEMM: ignored in FFN-only scope")
        print("Include LM head:        ignored in FFN-only scope")
    else:
        print(f"Include attention GEMM: {summary.include_attention}")
        print(f"Include LM head:        {summary.include_lm_head}")
    print(f"Chip traffic model:     {summary.chip_traffic_model}")
    print()
    print(f"Useful MACs:            {summary.useful_macs:,}")
    print(f"Useful ops:             {summary.useful_ops:,}")
    print(f"Mapped MACs:            {summary.mapped_macs:,}")
    print(f"Average utilization:    {summary.avg_utilization:.4f}")
    print(f"Tile invocations:       {summary.tile_invocations:,}")
    print(f"Macro invocations:      {summary.macro_invocations:,}")
    print(f"Skipped blocks/macros:  {summary.skipped_macro_invocations:,}")
    print(f"Weight updates:         {summary.weight_update_count:,}")
    print(f"Input updates:          {summary.input_update_count:,}")
    print()
    print(f"Total energy:           {fmt_energy_j(summary.total_energy_j)}")
    print(f"Effective TOPS/W:       {summary.effective_tops_per_w:.4f}")
    print(f"Estimated latency:      {summary.estimated_latency_s * 1e3:.6g} ms")
    print(f"Average power:          {summary.average_power_w:.6g} W")
    print()
    print("Energy breakdown")
    print("-" * 72)
    parts = [
        ("CIM macro compute", summary.cim_macro_energy_fj),
        ("Tile other compute", summary.tile_other_energy_fj),
        ("Chip SRAM traffic", summary.chip_sram_energy_fj),
        ("Tile reg writes", summary.tile_reg_energy_fj),
        ("Numeric weight update", summary.numeric_weight_update_energy_fj),
        ("Numeric input update", summary.numeric_input_update_energy_fj),
    ]
    for name, energy_fj in parts:
        pct = 100.0 * energy_fj / summary.total_energy_fj if summary.total_energy_fj else 0.0
        print(f"{name:22s} {fmt_energy_j(energy_fj * FJ_TO_J):>14s}  {pct:8.2f}%")
    print()
    print("Traffic breakdown")
    print("-" * 72)
    chip_input = sum(r.chip_input_bits for r in rows)
    chip_weight = sum(r.chip_weight_bits for r in rows)
    chip_output = sum(r.chip_output_bits for r in rows)
    chip_scale = sum(r.chip_scale_bits for r in rows)
    tile_input = sum(r.tile_input_bits for r in rows)
    tile_weight = sum(r.tile_weight_bits for r in rows)
    tile_output = sum(r.tile_output_bits for r in rows)
    tile_scale = sum(r.tile_scale_bits for r in rows)
    print(
        f"Chip SRAM bits: input={chip_input:,}, weight={chip_weight:,}, "
        f"output={chip_output:,}, scale={chip_scale:,}"
    )
    print(
        f"Tile reg bits:  input={tile_input:,}, weight={tile_weight:,}, "
        f"output={tile_output:,}, scale={tile_scale:,}"
    )
    print()
    print("Top workload terms by energy")
    print("-" * 72)
    for row in sorted(rows, key=lambda r: r.total_energy_fj, reverse=True)[:10]:
        pct = 100.0 * row.total_energy_fj / summary.total_energy_fj if summary.total_energy_fj else 0.0
        print(
            f"{row.name:28s} {row.kind:10s} "
            f"{fmt_energy_j(row.total_energy_fj * FJ_TO_J):>14s} "
            f"{pct:8.2f}% util={row.utilization:.4f}"
        )


def write_csv(path: Path, rows: List[WorkloadEnergy], summary: Summary) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "name",
                "kind",
                "m",
                "k",
                "n",
                "repetitions",
                "useful_macs",
                "useful_ops",
                "tile_invocations",
                "macro_invocations",
                "skipped_macro_invocations",
                "mapped_macs",
                "utilization",
                "chip_sram_bits",
                "chip_input_bits",
                "chip_weight_bits",
                "chip_output_bits",
                "chip_scale_bits",
                "tile_reg_bits",
                "tile_input_bits",
                "tile_weight_bits",
                "tile_output_bits",
                "tile_scale_bits",
                "resident_window_count",
                "weight_update_count",
                "input_update_count",
                "cim_macro_energy_fj",
                "tile_other_energy_fj",
                "chip_sram_energy_fj",
                "tile_reg_energy_fj",
                "numeric_weight_update_energy_fj",
                "numeric_input_update_energy_fj",
                "total_energy_fj",
            ],
        )
        writer.writeheader()
        for row in rows:
            data = asdict(row)
            data["total_energy_fj"] = row.total_energy_fj
            writer.writerow(data)

    summary_path = path.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(asdict(summary), indent=2), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Estimate absMX energy for OPT inference.")
    parser.add_argument("--model", choices=sorted(OPT_CONFIGS), default="opt-1.3b")
    parser.add_argument("--mode", choices=["prefill", "decode", "both"], default="both")
    parser.add_argument("--scope", choices=["ffn", "all"], default="ffn")
    parser.add_argument("--seq-len", type=int, default=512, help="Prompt/sequence length for prefill mode.")
    parser.add_argument("--context-len", type=int, default=512, help="Initial KV length for decode mode.")
    parser.add_argument("--generated-tokens", type=int, default=1, help="Generated token count for decode mode.")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--include-attention", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--include-lm-head", action=argparse.BooleanOptionalAction, default=True)

    parser.add_argument("--sram-rw-fj-per-bit", type=float, default=30.9425)
    parser.add_argument("--tile-reg-write-fj-per-bit", type=float, default=3.587)
    parser.add_argument("--cim-macro-compute-fj", type=float, default=82664.7)
    parser.add_argument("--tile-other-compute-fj", type=float, default=79628.0)
    parser.add_argument("--numeric-weight-update-fj-per-window", type=float, default=64 * 50994.0)
    parser.add_argument("--numeric-input-update-fj-per-vector", type=float, default=50994.0)
    parser.add_argument("--fc1-skip-rate", type=float, default=0.0)
    parser.add_argument("--fc2-skip-rate", type=float, default=0.0)

    parser.add_argument("--input-bits", type=int, default=8)
    parser.add_argument("--weight-bits", type=int, default=8)
    parser.add_argument("--output-bits", type=int, default=16)
    parser.add_argument("--scale-bits", type=int, default=8)
    parser.add_argument("--mx-block-size", type=int, default=32)
    parser.add_argument("--include-mx-scales", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--padded-tile-traffic", action=argparse.BooleanOptionalAction, default=False)

    parser.add_argument("--chip-input-multiplier", type=float, default=1.0)
    parser.add_argument("--chip-weight-multiplier", type=float, default=1.0)
    parser.add_argument("--chip-output-multiplier", type=float, default=1.0)
    parser.add_argument("--tile-input-multiplier", type=float, default=1.0)
    parser.add_argument("--tile-weight-multiplier", type=float, default=1.0)
    parser.add_argument("--tile-output-multiplier", type=float, default=1.0)
    parser.add_argument(
        "--chip-traffic-model",
        choices=["logical", "tile", "resident"],
        default="resident",
        help=(
            "logical counts unique tensors entering/leaving chip SRAM; "
            "tile counts each single-tile transfer occurrence; "
            "resident counts transfers at the resident chip matrix-window granularity."
        ),
    )
    parser.add_argument("--weight-reuse-across-m", action=argparse.BooleanOptionalAction, default=True)

    parser.add_argument("--tile-k", type=int, default=256)
    parser.add_argument("--tile-n", type=int, default=16)
    parser.add_argument("--macros-per-tile", type=int, default=8)
    parser.add_argument("--chip-tiles", type=int, default=16)
    parser.add_argument("--resident-k", type=int, default=1024)
    parser.add_argument("--resident-n", type=int, default=64)
    parser.add_argument("--cycles-per-tile", type=int, default=47)
    parser.add_argument("--frequency-hz", type=float, default=1.0e9)

    parser.add_argument("--csv", type=Path, default=None, help="Optional CSV output path.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    opt = OPT_CONFIGS[args.model]
    hw = HardwareConfig(
        tile_k=args.tile_k,
        tile_n=args.tile_n,
        macros_per_tile=args.macros_per_tile,
        chip_tiles=args.chip_tiles,
        resident_k=args.resident_k,
        resident_n=args.resident_n,
        cycles_per_tile_invocation=args.cycles_per_tile,
        frequency_hz=args.frequency_hz,
    )
    energy = EnergyParams(
        chip_sram_rw_per_bit_fj=args.sram_rw_fj_per_bit,
        tile_reg_write_per_bit_fj=args.tile_reg_write_fj_per_bit,
        cim_macro_compute_fj=args.cim_macro_compute_fj,
        tile_other_compute_fj=args.tile_other_compute_fj,
        numeric_weight_update_per_window_fj=args.numeric_weight_update_fj_per_window,
        numeric_input_update_per_vector_fj=args.numeric_input_update_fj_per_vector,
        fc1_skip_rate=args.fc1_skip_rate,
        fc2_skip_rate=args.fc2_skip_rate,
    )
    dataflow = DataflowConfig(
        input_bits=args.input_bits,
        weight_bits=args.weight_bits,
        output_bits=args.output_bits,
        scale_bits=args.scale_bits,
        mx_block_size=args.mx_block_size,
        include_mx_scale_bits=args.include_mx_scales,
        padded_tile_traffic=args.padded_tile_traffic,
        chip_input_multiplier=args.chip_input_multiplier,
        chip_weight_multiplier=args.chip_weight_multiplier,
        chip_output_multiplier=args.chip_output_multiplier,
        tile_input_multiplier=args.tile_input_multiplier,
        tile_weight_multiplier=args.tile_weight_multiplier,
        tile_output_multiplier=args.tile_output_multiplier,
        chip_traffic_model=args.chip_traffic_model,
        weight_reuse_across_m=args.weight_reuse_across_m,
    )

    workloads = build_workloads(args, opt)

    rows = [estimate_matmul_energy(w, hw, energy, dataflow) for w in workloads]
    summary = summarize(rows, args, hw)
    print_summary(summary, rows)

    if args.csv is not None:
        write_csv(args.csv, rows, summary)
        print()
        print(f"Wrote CSV:     {args.csv}")
        print(f"Wrote summary: {args.csv.with_suffix('.summary.json')}")


if __name__ == "__main__":
    main()
