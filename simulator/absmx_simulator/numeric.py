"""Tensor-level MXINT8 quantization, truncation, and fixed-ADC error utilities."""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import torch

from .scheduler import Policy


INT8_MAX = 127.0


def _pad_last(x: torch.Tensor, block_size: int) -> Tuple[torch.Tensor, int]:
    pad = (-x.shape[-1]) % block_size
    if not pad:
        return x, 0
    return torch.nn.functional.pad(x, (0, pad)), pad


def mxint8_integer_quantize(
    x: torch.Tensor,
    block_size: int = 32,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Return padded INT8 mantissas, true E8M0 exponents, scales, and pad count."""

    x_float, pad = _pad_last(x.float(), block_size)
    blocks = x_float.reshape(*x_float.shape[:-1], x_float.shape[-1] // block_size, block_size)
    max_abs = blocks.abs().amax(dim=-1)
    safe = max_abs.clamp(min=1e-38)
    exponents = torch.ceil(torch.log2(safe)).to(torch.int32)
    exponents = exponents.clamp(-127, 127)
    scales = torch.pow(2.0, exponents.float())
    q = torch.clamp(torch.round(blocks / scales.unsqueeze(-1) * INT8_MAX), -128, 127)
    q = q.to(torch.int32)
    q = torch.where(max_abs.unsqueeze(-1) == 0, torch.zeros_like(q), q)
    return q, exponents, scales, pad


def full_swing_integer_quantize(
    x: torch.Tensor,
    block_size: int = 32,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Return ideal full-swing INT8 blocks with an exact inverse block scale.

    This models the proposed pre-MX weight reformation upper bound.  Every
    nonzero block is scaled so its largest absolute mantissa is exactly 127.
    ``scales`` is the effective post-inverse scale (the original block max),
    while ``exponents`` retains the physical E8M0 storage exponent.  Real
    hardware would quantize the inverse gain to a small codebook; this ideal
    implementation intentionally measures the best case before that ablation.
    """

    x_float, pad = _pad_last(x.float(), block_size)
    blocks = x_float.reshape(*x_float.shape[:-1], x_float.shape[-1] // block_size, block_size)
    max_abs = blocks.abs().amax(dim=-1)
    safe = max_abs.clamp(min=1e-38)
    exponents = torch.ceil(torch.log2(safe)).to(torch.int32).clamp(-127, 127)
    q = torch.clamp(torch.round(blocks / safe.unsqueeze(-1) * INT8_MAX), -128, 127)
    q = q.to(torch.int32)
    q = torch.where(max_abs.unsqueeze(-1) == 0, torch.zeros_like(q), q)
    scales = torch.where(max_abs == 0, torch.ones_like(max_abs), max_abs)
    return q, exponents, scales, pad


def truncate_int8(q: torch.Tensor, precision_bits: int | torch.Tensor) -> torch.Tensor:
    """Drop low-order two's-complement bits while retaining the requested MSBs."""

    if isinstance(precision_bits, int):
        if precision_bits == 0:
            return torch.zeros_like(q)
        if precision_bits not in {4, 6, 8}:
            raise ValueError("precision_bits must be 0, 4, 6, or 8")
        drop = 8 - precision_bits
        return (q >> drop) << drop

    precision = precision_bits.to(device=q.device, dtype=torch.int32)
    while precision.dim() < q.dim():
        precision = precision.unsqueeze(-1)
    result = torch.zeros_like(q)
    for bits in (4, 6, 8):
        drop = 8 - bits
        candidate = (q >> drop) << drop
        result = torch.where(precision == bits, candidate, result)
    invalid = ~((precision == 0) | (precision == 4) | (precision == 6) | (precision == 8))
    if invalid.any():
        raise ValueError("precision map contains a value outside 0/4/6/8")
    return result


def mxint8_fake_quantize(
    x: torch.Tensor,
    precision_bits: int | torch.Tensor = 8,
    block_size: int = 32,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor | int]]:
    """MXINT8 fake-quantize and optionally drop low mantissa bits per block."""

    original_dtype = x.dtype
    original_length = x.shape[-1]
    q, exponents, scales, pad = mxint8_integer_quantize(x, block_size)
    q_truncated = truncate_int8(q, precision_bits)
    reconstructed = q_truncated.float() / INT8_MAX * scales.unsqueeze(-1)
    reconstructed = reconstructed.reshape(*x.shape[:-1], -1)[..., :original_length]
    return reconstructed.to(original_dtype), {
        "q": q,
        "q_truncated": q_truncated,
        "exponents": exponents,
        "scales": scales,
        "pad": pad,
    }


def full_swing_fake_quantize(
    x: torch.Tensor,
    precision_bits: int | torch.Tensor = 8,
    block_size: int = 32,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor | int]]:
    """Fake-quantize with ideal per-block full-swing weight reformation."""

    original_dtype = x.dtype
    original_length = x.shape[-1]
    q, exponents, scales, pad = full_swing_integer_quantize(x, block_size)
    q_truncated = truncate_int8(q, precision_bits)
    reconstructed = q_truncated.float() / INT8_MAX * scales.unsqueeze(-1)
    reconstructed = reconstructed.reshape(*x.shape[:-1], -1)[..., :original_length]
    return reconstructed.to(original_dtype), {
        "q": q,
        "q_truncated": q_truncated,
        "exponents": exponents,
        "scales": scales,
        "pad": pad,
    }


def digit_decompose_signed(q: torch.Tensor, digit_bits: int, precision_bits: int = 8) -> torch.Tensor:
    """Decompose signed INT8 values into little-endian unsigned radix digits."""

    if digit_bits not in {1, 2, 4}:
        raise ValueError("digit_bits must be 1, 2, or 4")
    q_truncated = truncate_int8(q.to(torch.int32), precision_bits)
    unsigned = q_truncated & 0xFF
    cycles = 0 if precision_bits == 0 else math.ceil(precision_bits / digit_bits)
    low_dropped = 8 - precision_bits
    mask = (1 << digit_bits) - 1
    digits = [((unsigned >> (low_dropped + i * digit_bits)) & mask) for i in range(cycles)]
    if not digits:
        return torch.empty((*q.shape, 0), device=q.device, dtype=torch.int32)
    return torch.stack(digits, dim=-1)


def digit_reconstruct_signed(digits: torch.Tensor, digit_bits: int, precision_bits: int = 8) -> torch.Tensor:
    """Reconstruct the signed INT8 integer represented by retained radix digits."""

    if precision_bits == 0:
        return torch.zeros(digits.shape[:-1], device=digits.device, dtype=torch.int32)
    low_dropped = 8 - precision_bits
    unsigned = torch.zeros(digits.shape[:-1], device=digits.device, dtype=torch.int32)
    for index in range(digits.shape[-1]):
        unsigned |= digits[..., index].to(torch.int32) << (low_dropped + index * digit_bits)
    return torch.where(unsigned >= 128, unsigned - 256, unsigned)


def precision_map_from_importance(
    activation_exponents: torch.Tensor,
    weight_exponent_profile: Optional[torch.Tensor],
    policy: Policy,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Backward-compatible precision-only view of the scheduled mode map."""

    precision, _, gaps = mode_maps_from_importance(
        activation_exponents, weight_exponent_profile, policy
    )
    return precision, gaps


def mode_maps_from_importance(
    activation_exponents: torch.Tensor,
    weight_exponent_profile: Optional[torch.Tensor],
    policy: Policy,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build retained-precision/radix maps from combined exponent gaps.

    A one-dimensional weight profile preserves the legacy activation-block
    schedule.  An exact ``[out_features, input_blocks]`` weight-exponent map
    produces ``[..., out_features, input_blocks]`` decisions so every output
    channel compares its own weight blocks.  ``group_size_blocks`` controls
    the input-block span of one controller decision group (32 blocks for a
    1024-element by 64-output absMX matrix tile).
    """

    combined = activation_exponents
    if weight_exponent_profile is not None:
        profile = weight_exponent_profile.to(combined.device)
        if profile.shape[-1] != combined.shape[-1]:
            raise ValueError("Weight and activation exponent block counts disagree")
        if profile.dim() == 1:
            while profile.dim() < combined.dim():
                profile = profile.unsqueeze(0)
            combined = combined + profile
        elif profile.dim() == 2:
            # activation: [..., input_blocks]
            # weight:     [out_features, input_blocks]
            # result:     [..., out_features, input_blocks]
            profile = profile.reshape(
                *([1] * (combined.dim() - 1)), *profile.shape
            )
            combined = combined.unsqueeze(-2) + profile
        else:
            raise ValueError(
                "weight_exponent_profile must be [blocks] or [out_features, blocks]"
            )
    blocks = combined.shape[-1]
    precision = torch.empty_like(combined, dtype=torch.int32)
    digit_bits = torch.empty_like(combined, dtype=torch.int32)
    # Preserve fractional effective exponents used by full-swing inverse-scale
    # scheduling; ordinary E8M0 inputs remain integer-valued and keep int32 gaps.
    gap_dtype = combined.dtype if combined.is_floating_point() else torch.int32
    gaps = torch.empty_like(combined, dtype=gap_dtype)
    group = min(policy.group_size_blocks, blocks)
    use_budget = getattr(policy, "admission_rule", "threshold") == "budget"
    budget = float(getattr(policy, "error_budget", 0.015625))
    for start in range(0, blocks, group):
        end = min(start + group, blocks)
        segment = combined[..., start:end]
        segment_gap = segment.amax(dim=-1, keepdim=True) - segment
        gaps[..., start:end] = segment_gap
        if use_budget:
            # Greedy cumulative-error admission: walk the gaps from the
            # largest (least significant) downward, rejecting while the
            # running sum of 2^-gap stays within the per-output budget.
            weight = torch.pow(2.0, -segment_gap.float())
            order = torch.argsort(weight, dim=-1)
            sorted_weight = torch.gather(weight, -1, order)
            cumulative = torch.cumsum(sorted_weight, dim=-1)
            reject_sorted = cumulative <= budget if budget > 0.0 else torch.zeros_like(
                cumulative, dtype=torch.bool
            )
            reject = torch.zeros_like(reject_sorted)
            reject.scatter_(-1, order, reject_sorted)
            precision[..., start:end] = torch.where(
                reject,
                torch.zeros_like(segment_gap, dtype=torch.int32),
                torch.full_like(segment_gap, 8, dtype=torch.int32),
            )
            digit_bits[..., start:end] = torch.full_like(
                segment_gap, 4, dtype=torch.int32
            )
            continue
        segment_precision = torch.empty_like(segment_gap, dtype=torch.int32)
        segment_digit = torch.empty_like(segment_gap, dtype=torch.int32)
        # Rules are sorted high-to-low in Policy; assign explicitly to avoid
        # relying on uninitialized values or a particular vectorized overwrite order.
        for index in range(segment_gap.shape[-1]):
            flat_gap = segment_gap[..., index]
            out = torch.full_like(flat_gap, 8, dtype=torch.int32)
            out_digit = torch.full_like(flat_gap, 4, dtype=torch.int32)
            for rule in reversed(policy.importance_rules):
                selected = flat_gap >= float(rule["min_exponent_gap"])
                out = torch.where(
                    selected,
                    torch.full_like(out, int(rule["precision_bits"])),
                    out,
                )
                out_digit = torch.where(
                    selected,
                    torch.full_like(out_digit, int(rule.get("digit_bits", 4))),
                    out_digit,
                )
            segment_precision[..., index] = out
            segment_digit[..., index] = out_digit
        precision[..., start:end] = segment_precision
        digit_bits[..., start:end] = segment_digit
    return precision, digit_bits, gaps


def _inject_adc_code_error(code: torch.Tensor, adc_bits: int) -> torch.Tensor:
    """Apply the existing paper-code probabilities at the per-conversion code level."""

    code_min = -(1 << (adc_bits - 1))
    code_max = (1 << (adc_bits - 1)) - 1
    random = torch.rand(code.shape, device=code.device)
    result = code.clone()
    result = torch.where(random < 0.20, result + 1.0, result)
    result = torch.where((random >= 0.20) & (random < 0.30), result - 1.0, result)
    gaussian_mask = (random >= 0.30) & (random < 0.36)
    gaussian = torch.round(torch.randn(code.shape, device=code.device) * 2.0)
    result = torch.where(gaussian_mask, result + gaussian, result)
    return result.clamp(code_min, code_max)


_ADC_RAW_STAT_KEYS = (
    "adc_conversions",
    "adc_saturation_count",
    "adc_abs_code_sum",
    "adc_code_count",
    "partial_signal_sq_sum",
    "partial_error_sq_sum",
)


def fixed_adc_linear(
    x: torch.Tensor,
    weight: Optional[torch.Tensor],
    bias: Optional[torch.Tensor] = None,
    *,
    precision_bits: int | torch.Tensor = 8,
    digit_bits: int | torch.Tensor = 4,
    block_size: int = 32,
    adc_bits: int = 6,
    input_mapping: str = "full_scale",
    full_scale_fraction: float = 1.0,
    transfer_model: str = "fixed_range_quantizer",
    paper_sndr_db: float = 37.0,
    inject_nonideality: bool = False,
    weight_q: Optional[torch.Tensor] = None,
    weight_scales: Optional[torch.Tensor] = None,
    mbs_sigma_fraction: float = 0.0,
    sc_stream_length: int = 0,
    sc_field_bits: int = 3,
    vector_chunk: int = 0,
    dual_offset: bool = False,
    collect_adc_stats: bool = True,
    known_binary_admission: bool = False,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Row-chunked wrapper around the exact per-digit kernel.

    ``vector_chunk`` bounds how many activation vectors are expanded into
    [vector, output, block] tensors at once (0 disables chunking).  Chunking
    keeps peak memory flat for long sequences with per-output admission maps.
    The EFDA budget scheduler may declare its 0/8-bit precision and 4-bit
    digit maps known, since it always retains the dominant block.
    """

    kernel_kwargs = dict(
        block_size=block_size,
        adc_bits=adc_bits,
        input_mapping=input_mapping,
        full_scale_fraction=full_scale_fraction,
        transfer_model=transfer_model,
        paper_sndr_db=paper_sndr_db,
        inject_nonideality=inject_nonideality,
        weight_q=weight_q,
        weight_scales=weight_scales,
        mbs_sigma_fraction=mbs_sigma_fraction,
        sc_stream_length=sc_stream_length,
        sc_field_bits=sc_field_bits,
        dual_offset=dual_offset,
        collect_adc_stats=collect_adc_stats,
        known_binary_admission=known_binary_admission,
    )
    rows = x.reshape(-1, x.shape[-1]).shape[0]
    if vector_chunk <= 0 or rows <= vector_chunk:
        return _fixed_adc_linear_core(
            x, weight, bias,
            precision_bits=precision_bits, digit_bits=digit_bits,
            **kernel_kwargs,
        )

    lead_shape = x.shape[:-1]
    flat_x = x.reshape(rows, x.shape[-1])

    def slice_map(value: int | torch.Tensor, start: int, end: int):
        if not torch.is_tensor(value):
            return value
        return value.reshape(rows, -1)[start:end]

    outputs = []
    totals = {key: 0.0 for key in _ADC_RAW_STAT_KEYS}
    last_stats: Dict[str, float] = {}
    for start in range(0, rows, vector_chunk):
        end = min(start + vector_chunk, rows)
        out_slice, stats_slice = _fixed_adc_linear_core(
            flat_x[start:end], weight, bias,
            precision_bits=slice_map(precision_bits, start, end),
            digit_bits=slice_map(digit_bits, start, end),
            **kernel_kwargs,
        )
        outputs.append(out_slice)
        for key in _ADC_RAW_STAT_KEYS:
            totals[key] += float(stats_slice[key])
        last_stats = stats_slice
    stats = dict(last_stats)
    stats.update(totals)
    code_max = float((1 << (adc_bits - 1)) - 1)
    count = totals["adc_code_count"]
    stats["adc_saturation_rate"] = (
        totals["adc_saturation_count"] / count if count else 0.0
    )
    stats["adc_code_utilization"] = (
        totals["adc_abs_code_sum"] / (count * code_max) if count else 0.0
    )
    stats["partial_adc_sqnr_db"] = (
        10.0
        * math.log10(
            max(totals["partial_signal_sq_sum"], 1e-30)
            / totals["partial_error_sq_sum"]
        )
        if totals["partial_error_sq_sum"]
        else float("inf")
    )
    output = torch.cat(outputs, dim=0).reshape(*lead_shape, -1)
    return output, stats


def _fixed_adc_linear_core(
    x: torch.Tensor,
    weight: Optional[torch.Tensor],
    bias: Optional[torch.Tensor] = None,
    *,
    precision_bits: int | torch.Tensor = 8,
    digit_bits: int | torch.Tensor = 4,
    block_size: int = 32,
    adc_bits: int = 6,
    input_mapping: str = "full_scale",
    full_scale_fraction: float = 1.0,
    transfer_model: str = "fixed_range_quantizer",
    paper_sndr_db: float = 37.0,
    inject_nonideality: bool = False,
    weight_q: Optional[torch.Tensor] = None,
    weight_scales: Optional[torch.Tensor] = None,
    mbs_sigma_fraction: float = 0.0,
    sc_stream_length: int = 0,
    sc_field_bits: int = 3,
    dual_offset: bool = False,
    collect_adc_stats: bool = True,
    known_binary_admission: bool = False,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Execute block MXINT8 MACs through a fixed-resolution ADC per input digit.

    Activations use offset-binary slicing: q = sum(d_t*2^shift_t) - 128.
    The -128 weight-sum correction is applied once after digit recombination.
    `full_scale` remaps every valid 1/2/4-bit digit range to the same ADC input
    span; `raw_4bit_reference` keeps the original 4-bit reference and therefore
    under-utilizes ADC codes in narrower modes.
    """

    if input_mapping not in {"full_scale", "raw_4bit_reference"}:
        raise ValueError("input_mapping must be full_scale or raw_4bit_reference")
    if adc_bits != 6:
        raise ValueError("The requested design fixes the SC-ADC at 6 bits")
    if not (0.0 < full_scale_fraction <= 1.0):
        raise ValueError("full_scale_fraction must be in (0, 1]")
    if transfer_model not in {"fixed_range_quantizer", "paper_sndr_surrogate", "ideal"}:
        raise ValueError(
            "transfer_model must be fixed_range_quantizer, paper_sndr_surrogate, or ideal"
        )

    original_dtype = x.dtype
    original_shape = x.shape
    in_features = original_shape[-1]
    x_q, _, x_scales, x_pad = mxint8_integer_quantize(x, block_size)
    x_q = x_q.reshape(-1, x_q.shape[-2], block_size)
    x_scales = x_scales.reshape(-1, x_scales.shape[-1])
    batch_vectors, blocks, _ = x_q.shape

    if weight_q is None or weight_scales is None:
        if weight is None:
            raise ValueError("weight or pre-quantized weight_q/weight_scales is required")
        weight_q, _, weight_scales, weight_pad = mxint8_integer_quantize(weight, block_size)
        if weight_pad != x_pad:
            raise ValueError("Activation and weight padding disagree")
    weight_q = weight_q.to(device=x.device, dtype=torch.int32)
    weight_scales = weight_scales.to(device=x.device, dtype=torch.float32)
    out_features = weight_q.shape[0]
    if weight_q.shape[1] != blocks:
        raise ValueError("Weight and activation MX block counts disagree")

    def block_map(value: int | torch.Tensor, name: str) -> torch.Tensor:
        if isinstance(value, int):
            return torch.full(
                (batch_vectors, out_features, blocks),
                value,
                device=x.device,
                dtype=torch.int32,
            )
        mapped = value.to(device=x.device, dtype=torch.int32)
        legacy_elements = batch_vectors * blocks
        exact_elements = batch_vectors * out_features * blocks
        if mapped.numel() == legacy_elements:
            return mapped.reshape(batch_vectors, 1, blocks).expand(
                -1, out_features, -1
            )
        if mapped.numel() == exact_elements:
            return mapped.reshape(batch_vectors, out_features, blocks)
        raise ValueError(
            f"{name} must contain either batch_vectors*blocks "
            f"({legacy_elements}) or batch_vectors*out_features*blocks "
            f"({exact_elements}) entries, got {mapped.numel()}"
        )

    precision_map = block_map(precision_bits, "precision_bits")
    digit_map = block_map(digit_bits, "digit_bits")
    if known_binary_admission:
        pairs = [(8, 4)]
    else:
        if (~((precision_map == 0) | (precision_map == 4) | (precision_map == 6) | (precision_map == 8))).any():
            raise ValueError("precision map contains a value outside 0/4/6/8")
        if (~((digit_map == 1) | (digit_map == 2) | (digit_map == 4))).any():
            raise ValueError("digit map contains a value outside 1/2/4")
        pairs = [
            (int(p), int(r))
            for p in torch.unique(precision_map).tolist()
            for r in torch.unique(digit_map).tolist()
        ]

    # For two ideal 4-bit digits, merging then removing the offsets is the
    # signed INT8 dot product. The largest 32-term integer sum is exact in FP32.
    ideal_signed_dot = (
        known_binary_admission and block_size == 32 and transfer_model == "ideal"
        and not (collect_adc_stats or sc_stream_length or mbs_sigma_fraction or inject_nonideality)
    )
    if ideal_signed_dot:
        accumulated_int = torch.einsum("bpk,npk->bnp", x_q.float(), weight_q.float())
        accumulated_int = accumulated_int.masked_fill(precision_map == 0, 0.0)
        pairs = []
    else:
        accumulated_int = torch.zeros(
            batch_vectors, out_features, blocks, device=x.device, dtype=torch.float32
        )
        weight_sum = weight_q.float().sum(dim=-1)
        weight_operand = weight_q.float() + 128 if dual_offset else weight_q.float()
    code_max = float((1 << (adc_bits - 1)) - 1)
    code_min = float(-(1 << (adc_bits - 1)))
    ref_digit_max = float((1 << 4) - 1)
    stats = {
        "adc_conversions": 0.0,
        "adc_saturation_count": 0.0,
        "adc_abs_code_sum": 0.0,
        "adc_code_count": 0.0,
        "partial_signal_sq_sum": 0.0,
        "partial_error_sq_sum": 0.0,
    }

    for precision, radix in pairs:
        precision = int(precision)
        radix = int(radix)
        if precision == 0:
            continue
        mode_mask = (precision_map == precision) & (digit_map == radix)
        if not known_binary_admission and not mode_mask.any():
            continue
        q_truncated = truncate_int8(x_q, precision)
        offset = q_truncated + 128
        low_dropped = 8 - precision
        cycles = math.ceil(precision / radix)
        mode_accum = torch.zeros_like(accumulated_int)

        for cycle in range(cycles):
            shift = low_dropped + cycle * radix
            valid_bits = min(radix, 8 - shift)
            digit_max = float((1 << valid_bits) - 1)
            digit = (offset >> shift) & int(digit_max)
            partial = torch.einsum(
                "bpk,npk->bnp", digit.float(), weight_operand
            )
            adc_digit_max = digit_max if input_mapping == "full_scale" else ref_digit_max
            full_scale = adc_digit_max * (255.0 if dual_offset else 127.0) * float(block_size) * full_scale_fraction
            adc_lsb = full_scale / code_max
            if mbs_sigma_fraction > 0.0:
                # Array-side MBS weighting error: the compute-line voltage is
                # already perturbed before the ADC samples it.
                partial = partial + torch.randn_like(partial) * (
                    mbs_sigma_fraction * full_scale
                )
            if collect_adc_stats or inject_nonideality or transfer_model == "fixed_range_quantizer":
                unbounded_code = partial / adc_lsb
                code = torch.round(unbounded_code).clamp(code_min, code_max)
                saturation = (unbounded_code < code_min) | (unbounded_code > code_max)
            if transfer_model == "ideal":
                # Exact reconstruction: isolates admission / MBS / SC effects
                # from conversion noise in per-source ablations.
                if collect_adc_stats:
                    saturation = torch.zeros_like(saturation)
                reconstructed = partial
            elif transfer_model == "paper_sndr_surrogate":
                # The paper-SNDR surrogate does not impose a clipping transfer;
                # fixed-range saturation is evaluated only by the stress backend.
                if collect_adc_stats:
                    saturation = torch.zeros_like(saturation)
                if dual_offset:
                    # SNDR is specified for a sine's AC signal. Use the
                    # calibrated effective ADC window as peak amplitude.
                    signal_rms = full_scale / math.sqrt(2.0)
                else:
                    signal_rms = torch.sqrt(
                        partial.square().masked_fill(~mode_mask, 0).sum() / mode_mask.sum().clamp_min(1)
                    )
                effective_sndr_db = paper_sndr_db
                if input_mapping == "raw_4bit_reference":
                    effective_sndr_db += 20.0 * math.log10(max(digit_max / ref_digit_max, 1e-12))
                noise_rms = signal_rms / (10.0 ** (effective_sndr_db / 20.0))
                reconstructed = partial + torch.randn_like(partial) * noise_rms
                if inject_nonideality:
                    noisy_code = _inject_adc_code_error(code, adc_bits)
                    reconstructed = reconstructed + (noisy_code - code) * adc_lsb
            else:
                if inject_nonideality:
                    code = _inject_adc_code_error(code, adc_bits)
                reconstructed = code * adc_lsb
            mode_accum = mode_accum + reconstructed * float(1 << shift)
            last_adc_lsb = adc_lsb

            if not collect_adc_stats:
                continue
            active_partial = partial[mode_mask]
            active_reconstructed = reconstructed[mode_mask]
            active_code = code[mode_mask]
            count = float(active_partial.numel())
            stats["adc_conversions"] += count
            stats["adc_saturation_count"] += float(saturation[mode_mask].sum().item())
            stats["adc_abs_code_sum"] += float(active_code.abs().sum().item())
            stats["adc_code_count"] += count
            stats["partial_signal_sq_sum"] += float(active_partial.square().sum().item())
            stats["partial_error_sq_sum"] += float(
                (active_reconstructed - active_partial).square().sum().item()
            )

        if sc_stream_length > 0:
            # The low sc_field_bits of each merged block result are carried by
            # a length-L Bernoulli stream (unbiased, variance r(1-r)/L).
            # Applied after digit recombination so the stochastic field is not
            # amplified by the 2^shift merge (2026-07-24 calibration finding).
            field = float(1 << sc_field_bits) * last_adc_lsb
            high = torch.floor(mode_accum / field) * field
            frac = ((mode_accum - high) / field).clamp(0.0, 1.0)
            counts = torch.distributions.Binomial(
                total_count=sc_stream_length, probs=frac
            ).sample()
            mode_accum = high + field * counts / float(sc_stream_length)
        # Offset-binary correction is digital and is applied once per active block.
        mode_accum = mode_accum - 128.0 * weight_sum.unsqueeze(0)
        if dual_offset:
            # Correct each block before applying that block's shared scale.
            mode_accum = mode_accum - 128.0 * q_truncated.float().sum(-1).unsqueeze(1)
            mode_accum = mode_accum - block_size * 128.0 ** 2
        accumulated_int = accumulated_int + torch.where(
            mode_mask, mode_accum, torch.zeros_like(mode_accum)
        )

    scale = x_scales.unsqueeze(1) * weight_scales.unsqueeze(0) / (INT8_MAX * INT8_MAX)
    output = (accumulated_int * scale).sum(dim=-1)
    if bias is not None:
        output = output + bias.to(device=x.device, dtype=torch.float32)
    output = output.reshape(*original_shape[:-1], out_features).to(original_dtype)

    code_count = stats["adc_code_count"]
    error_sq = stats["partial_error_sq_sum"]
    signal_sq = stats["partial_signal_sq_sum"]
    stats["adc_saturation_rate"] = (
        stats["adc_saturation_count"] / code_count if code_count else 0.0
    )
    stats["adc_code_utilization"] = (
        stats["adc_abs_code_sum"] / (code_count * code_max) if code_count else 0.0
    )
    stats["partial_adc_sqnr_db"] = (
        10.0 * math.log10(max(signal_sq, 1e-30) / error_sq)
        if error_sq else float("inf")
    )
    stats["input_mapping"] = input_mapping
    stats["full_scale_fraction"] = full_scale_fraction
    stats["transfer_model"] = transfer_model
    stats["paper_sndr_db"] = paper_sndr_db
    stats["saturation_modeled"] = transfer_model == "fixed_range_quantizer"
    stats["adc_bits"] = float(adc_bits)
    return output, stats


def fixed_adc_conv2d(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    *,
    stride: int | Tuple[int, int] = 1,
    padding: int | Tuple[int, int] = 0,
    dilation: int | Tuple[int, int] = 1,
    groups: int = 1,
    precision_bits: int = 8,
    digit_bits: int = 4,
    block_size: int = 32,
    adc_bits: int = 6,
    input_mapping: str = "full_scale",
    full_scale_fraction: float = 0.15,
    transfer_model: str = "paper_sndr_surrogate",
    paper_sndr_db: float = 37.0,
    inject_nonideality: bool = False,
    max_partial_elements: int = 8_000_000,
    weight_q: Optional[torch.Tensor] = None,
    weight_scales: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Lower a Conv2d to patch GEMM and execute every patch through fixed_adc_linear."""

    if groups != 1:
        raise NotImplementedError("fixed_adc_conv2d currently supports groups=1 only")
    if x.dim() != 4 or weight.dim() != 4:
        raise ValueError("Conv2d input/weight must be 4-D")
    kernel_h, kernel_w = weight.shape[-2:]
    stride_pair = (stride, stride) if isinstance(stride, int) else tuple(stride)
    padding_pair = (padding, padding) if isinstance(padding, int) else tuple(padding)
    dilation_pair = (dilation, dilation) if isinstance(dilation, int) else tuple(dilation)
    out_h = (
        x.shape[-2] + 2 * padding_pair[0] - dilation_pair[0] * (kernel_h - 1) - 1
    ) // stride_pair[0] + 1
    out_w = (
        x.shape[-1] + 2 * padding_pair[1] - dilation_pair[1] * (kernel_w - 1) - 1
    ) // stride_pair[1] + 1

    patches = torch.nn.functional.unfold(
        x,
        kernel_size=(kernel_h, kernel_w),
        dilation=dilation_pair,
        padding=padding_pair,
        stride=stride_pair,
    )
    # [B, K, L] -> [B*L, K]
    patches = patches.transpose(1, 2).reshape(-1, patches.shape[1])
    flat_weight = weight.reshape(weight.shape[0], -1)
    if weight_q is None or weight_scales is None:
        weight_q, _, weight_scales, _ = mxint8_integer_quantize(flat_weight, block_size)
    blocks = weight_q.shape[1]
    out_channels = weight.shape[0]
    chunk_size = max(
        1,
        min(
            patches.shape[0],
            int(max_partial_elements) // max(1, out_channels * blocks),
        ),
    )
    outputs = []
    totals = {
        "adc_conversions": 0.0,
        "adc_saturation_count": 0.0,
        "adc_abs_code_sum": 0.0,
        "adc_code_count": 0.0,
        "partial_signal_sq_sum": 0.0,
        "partial_error_sq_sum": 0.0,
    }
    for start in range(0, patches.shape[0], chunk_size):
        end = min(start + chunk_size, patches.shape[0])
        output, stats = fixed_adc_linear(
            patches[start:end],
            None,
            bias,
            precision_bits=precision_bits,
            digit_bits=digit_bits,
            block_size=block_size,
            adc_bits=adc_bits,
            input_mapping=input_mapping,
            full_scale_fraction=full_scale_fraction,
            transfer_model=transfer_model,
            paper_sndr_db=paper_sndr_db,
            inject_nonideality=inject_nonideality,
            weight_q=weight_q,
            weight_scales=weight_scales,
        )
        outputs.append(output)
        for key in totals:
            totals[key] += float(stats[key])

    matrix = torch.cat(outputs, dim=0)
    matrix = matrix.reshape(x.shape[0], out_h * out_w, out_channels)
    output = matrix.transpose(1, 2).reshape(x.shape[0], out_channels, out_h, out_w)
    code_max = float((1 << (adc_bits - 1)) - 1)
    code_count = totals["adc_code_count"]
    error_sq = totals["partial_error_sq_sum"]
    signal_sq = totals["partial_signal_sq_sum"]
    totals.update(
        {
            "adc_saturation_rate": (
                totals["adc_saturation_count"] / code_count if code_count else 0.0
            ),
            "adc_code_utilization": (
                totals["adc_abs_code_sum"] / (code_count * code_max) if code_count else 0.0
            ),
            "partial_adc_sqnr_db": (
                10.0 * math.log10(max(signal_sq, 1e-30) / error_sq)
                if error_sq else float("inf")
            ),
            "input_mapping": input_mapping,
            "full_scale_fraction": full_scale_fraction,
            "transfer_model": transfer_model,
            "paper_sndr_db": paper_sndr_db,
            "saturation_modeled": transfer_model == "fixed_range_quantizer",
        }
    )
    return output.to(dtype=x.dtype), totals


def weight_exponent_profile(
    weight: torch.Tensor,
    block_size: int = 32,
    reduction: str = "max",
    encoding: str = "e8m0",
) -> torch.Tensor:
    """Return a schedulable weight-scale profile for the selected encoding."""

    if encoding == "e8m0":
        _, exponents, _, _ = mxint8_integer_quantize(weight, block_size)
    elif encoding == "full_swing_exact":
        _, _, scales, _ = full_swing_integer_quantize(weight, block_size)
        exponents = torch.log2(scales.clamp_min(1e-38))
    else:
        raise ValueError("encoding must be e8m0 or full_swing_exact")
    if reduction == "none":
        return exponents
    if reduction == "max":
        return exponents.amax(dim=0)
    if reduction == "mean":
        reduced = exponents.float().mean(dim=0)
        return reduced.round().to(torch.int32) if encoding == "e8m0" else reduced
    if reduction.startswith("p"):
        quantile = float(reduction[1:]) / 100.0
        reduced = torch.quantile(exponents.float(), quantile, dim=0)
        return reduced.round().to(torch.int32) if encoding == "e8m0" else reduced
    raise ValueError(
        "weight_importance_reduction must be none, max, mean, or pXX (for example p90)"
    )


def fixed_adc_output_error(output: torch.Tensor) -> torch.Tensor:
    """Existing paper-code output-level approximation of fixed SC-ADC error.

    This is deliberately labeled approximate: it reproduces the probabilities
    used by the existing full-model hook, not a transistor-level ADC simulation.
    """

    original_dtype = output.dtype
    out = output.float()
    random = torch.rand_like(out)
    rel_lsb = 1.0 / 31.0
    noisy = out.clone()
    noisy = torch.where(random < 0.20, out * (1.0 + rel_lsb), noisy)
    noisy = torch.where((random >= 0.20) & (random < 0.30), out * (1.0 - rel_lsb), noisy)
    gaussian_mask = (random >= 0.30) & (random < 0.36)
    gaussian = torch.randn_like(out) * (2.0 * rel_lsb)
    noisy = torch.where(gaussian_mask, out * (1.0 + gaussian), noisy)
    return noisy.to(original_dtype)


def tensor_metrics(reference: torch.Tensor, candidate: torch.Tensor) -> Dict[str, float]:
    ref = reference.float().reshape(-1)
    cand = candidate.float().reshape(-1)
    error = cand - ref
    mse = torch.mean(error.square()).item()
    signal = torch.mean(ref.square()).item()
    cosine = torch.nn.functional.cosine_similarity(ref.unsqueeze(0), cand.unsqueeze(0)).item()
    sqnr = float("inf") if mse == 0 else 10.0 * math.log10(max(signal, 1e-30) / mse)
    return {
        "mse": mse,
        "rmse": math.sqrt(mse),
        "mae": torch.mean(error.abs()).item(),
        "max_abs_error": error.abs().amax().item(),
        "cosine_similarity": cosine,
        "sqnr_db": sqnr,
    }


def run_tensor_experiment(
    config: Dict[str, Any],
    m: int = 8,
    k: int = 256,
    n: int = 16,
) -> Dict[str, Any]:
    seed = int(config["accuracy"]["seed"])
    torch.manual_seed(seed)
    block = int(config["hardware"]["mx_block_size"])
    x = torch.randn(m, k)
    weight = torch.randn(n, k)
    reference = x @ weight.t()
    weight_q, _, weight_scales, _ = mxint8_integer_quantize(weight, block)
    records = []
    for precision in (8, 0):
        digit = 4
        q, _, _, _ = mxint8_integer_quantize(x, block)
        digits = digit_decompose_signed(q, digit, precision)
        reconstructed = digit_reconstruct_signed(digits, digit, precision)
        candidate, adc_stats = fixed_adc_linear(
            x,
            None,
            precision_bits=precision,
            digit_bits=digit,
            block_size=block,
            adc_bits=int(config["hardware"]["fixed_adc_bits"]),
            input_mapping=str(config["fixed_adc_model"]["input_mapping"]),
            full_scale_fraction=float(config["fixed_adc_model"]["full_scale_fraction"]),
            transfer_model=str(config["fixed_adc_model"]["transfer_model"]),
            paper_sndr_db=float(config["fixed_adc_model"]["paper_sndr_db"]),
            inject_nonideality=(
                config["fixed_adc_model"]["nonideality_model"] == "existing_probabilistic"
            ),
            weight_q=weight_q,
            weight_scales=weight_scales,
        )
        records.append(
            {
                "admitted": precision == 8,
                "precision_bits": precision,
                "digit_bits": digit,
                "digit_cycles": 0 if precision == 0 else 2,
                "integer_reconstruction_exact": bool(
                    torch.equal(reconstructed, truncate_int8(q, precision))
                ),
                "adc_saturation_rate": adc_stats["adc_saturation_rate"],
                "adc_code_utilization": adc_stats["adc_code_utilization"],
                "partial_adc_sqnr_db": adc_stats["partial_adc_sqnr_db"],
                "adc_conversions": adc_stats["adc_conversions"],
                **tensor_metrics(reference, candidate),
            }
        )
    return {
        "backend": "tensor",
        "shape": {"m": m, "k": k, "n": n},
        "seed": seed,
        "records": records,
        "fixed_adc": {
            "bits": int(config["hardware"]["fixed_adc_bits"]),
            "input_mapping": config["fixed_adc_model"]["input_mapping"],
            "adaptive": False,
        },
        "interpretation": (
            "The MX controller now makes only an admit/skip decision. Admitted work uses "
            "the fixed two-cycle 4-bit-digit MXINT8 path; skipped work produces no payload "
            "transfer, CIM, ADC, or hybrid-adder activity."
        ),
    }
