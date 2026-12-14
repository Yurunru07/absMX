"""Analytical attention mapping and host-side costs."""

from __future__ import annotations

import math

from absmx_power_model import MatmulWorkload


def build_cim_attention(model, phase, work):
    """Map projections and dynamic K/V operands onto the existing CIM tiles."""
    prefill = phase == "prefill"
    batch = work["batch_size"]
    vectors = work["seq_len"] if prefill else work["generated_tokens"]
    layers = model.num_layers
    depth = model.head_dim
    kv_heads = model.num_kv_heads
    query_heads = model.num_heads
    hidden = model.hidden_size
    q_width = query_heads * depth
    kv_width = kv_heads * depth
    if prefill:
        m, repeats = batch * vectors, layers
        blocks = (
            (min(start + work["attention_query_tile"], vectors) - start, start)
            for start in range(0, vectors, work["attention_query_tile"])
        )
    else:
        m, repeats = batch, layers * vectors
        blocks = ((1, work["context_len"] + index) for index in range(vectors))
    for name, k, n in (
        ("q_projection", hidden, q_width),
        ("k_projection", hidden, kv_width),
        ("v_projection", hidden, kv_width),
        ("output_projection", q_width, hidden),
    ):
        yield MatmulWorkload(
            f"{phase}_{name}", m, k, n, repeats, name, serial_rounds=repeats,
        )

    # One K/V head supplies all its associated query heads. Reuse its
    # resident operand across the rows of a grouped query block.
    repeats = layers * batch * kv_heads
    for index, (queries, previous) in enumerate(blocks):
        keys = previous + queries
        m = queries * (query_heads // kv_heads)
        useful_macs = (
            layers * batch * query_heads * depth
            * (queries * previous + queries * (queries + 1) // 2)
        )
        for name, k, n in (("qk", depth, keys), ("pv", keys, depth)):
            yield MatmulWorkload(
                f"{phase}_{name}_{index + 1}", m, k, n, repeats, name,
                active_macs=useful_macs, serial_rounds=layers,
            )


def estimate_host_non_mac(model, phase, work, settings):
    """Count non-MAC activity and tensor crossings for the CIM attention path."""
    prefill = phase == "prefill"
    prompt = work["seq_len"] if prefill else work["context_len"]
    vectors = prompt if prefill else work["generated_tokens"]
    pairs = vectors * (2 * prompt + vectors + 1) // 2
    if prefill:
        pairs = prompt * (prompt + 1) // 2
    replicas = work["batch_size"] * model.num_layers
    rows = replicas * vectors
    hidden = model.hidden_size
    qk_width = (model.num_heads + model.num_kv_heads) * model.head_dim
    softmax_elements = replicas * model.num_heads * pairs
    kv_width = model.num_kv_heads * model.head_dim
    kv_read_elements = 2 * replicas * kv_width * (prompt if prefill else pairs)
    vector_elements = {
        "normalization": rows * (2 * hidden + (qk_width if model.gated_ffn else 0)),
        "rope": rows * qk_width if model.gated_ffn else 0,
        "ffn_activation": rows * model.ffn_dim * (2 if model.gated_ffn else 1),
        "residual": rows * 2 * hidden,
    }
    transfer_elements = (
        2 * softmax_elements  # valid scores to host and probabilities back
        + 4 * rows * hidden  # input and output of each of two sublayers
        + 2 * rows * qk_width * int(model.gated_ffn)  # Q/K norm and RoPE
        + rows * model.ffn_dim * (3 if model.gated_ffn else 2)
    )
    link_bytes = transfer_elements * settings["link_bytes_per_element"]
    total_vector_elements = sum(vector_elements.values())
    result = {
        "total_macs": 0,
        "causal_query_key_pairs_per_sequence": pairs,
        "softmax_elements": softmax_elements,
        # Logical cache volumes; CIM mapping accounts for actual K/V operand
        # loads according to tiling and reuse. They are not host traffic.
        "logical_kv_read_elements": kv_read_elements,
        "logical_kv_write_elements": 2 * rows * kv_width,
        "vector_elements": total_vector_elements,
        **{f"{name}_elements": count for name, count in vector_elements.items()},
        "host_memory_bytes": link_bytes,  # one host buffer staging access per transferred byte
        "host_cim_transfer_bytes": link_bytes,
        "latency_s": None,
        "energy_j": None,
    }
    if settings["softmax_elements_per_s"] is not None:
        result["latency_s"] = (
            softmax_elements / settings["softmax_elements_per_s"]
            + total_vector_elements / settings["vector_elements_per_s"]
            + link_bytes / settings["memory_bytes_per_s"]
            + link_bytes / settings["link_bytes_per_s"]
        )
    if settings["pj_per_softmax_element"] is not None:
        result["energy_j"] = 1e-12 * (
            softmax_elements * settings["pj_per_softmax_element"]
            + total_vector_elements * settings["pj_per_vector_element"]
            + link_bytes * settings["pj_per_memory_byte"]
            + link_bytes * settings["pj_per_link_byte"]
        )
    return result


def estimate_attention(model, phase, prompt, steps, batch, settings):
    """Count causal attention, cache traffic and CIM/host tensor transfers."""
    layers = model.num_layers
    hidden = model.hidden_size
    heads = model.num_heads
    head_dim = model.head_dim
    q_width = heads * head_dim
    kv_width = model.num_kv_heads * head_dim
    vectors = prompt if phase == "prefill" else steps
    # Each newly processed token attends to itself. Prefill uses the valid
    # triangle; decode advances from prompt+1 through prompt+steps.
    pairs = (
        prompt * (prompt + 1) // 2 if phase == "prefill"
        else steps * (2 * prompt + steps + 1) // 2
    )
    replicas = batch * layers
    macs = {
        "qkv_projection": replicas * vectors * hidden * (q_width + 2 * kv_width),
        "output_projection": replicas * vectors * q_width * hidden,
        "qk": replicas * heads * head_dim * pairs,
        "pv": replicas * heads * head_dim * pairs,
    }
    softmax_elements = replicas * heads * pairs
    kv_read_tokens = prompt if phase == "prefill" else pairs
    kv_bytes_per_token = 2 * kv_width * settings["kv_bytes_per_element"]
    kv_read_bytes = replicas * kv_read_tokens * kv_bytes_per_token
    kv_write_bytes = replicas * vectors * kv_bytes_per_token
    weight_loads = 1 if phase == "prefill" else steps
    # Reuse projection weights across the batch. The decode estimate reloads
    # weights each step; GQA reuses each K/V element across its query heads.
    projection_weight_bytes = (
        layers * weight_loads * hidden * (2 * q_width + 2 * kv_width)
        * settings["weight_bytes_per_element"]
    )
    host_memory_bytes = projection_weight_bytes + kv_read_bytes + kv_write_bytes
    link_bytes = replicas * vectors * 2 * hidden * settings["link_bytes_per_element"]
    result = {
        "macs": macs, "total_macs": sum(macs.values()),
        "causal_query_key_pairs_per_sequence": pairs,
        "softmax_elements": softmax_elements,
        "kv_read_bytes": kv_read_bytes, "kv_write_bytes": kv_write_bytes,
        "projection_weight_read_bytes": projection_weight_bytes,
        "host_memory_bytes": host_memory_bytes, "host_cim_transfer_bytes": link_bytes,
        "latency_s": None, "energy_j": None,
    }
    if settings["mac_per_s"] is not None:
        result["latency_s"] = (
            result["total_macs"] / settings["mac_per_s"]
            + softmax_elements / settings["softmax_elements_per_s"]
            + host_memory_bytes / settings["memory_bytes_per_s"]
            + link_bytes / settings["link_bytes_per_s"]
        )
    if settings["pj_per_mac"] is not None:
        result["energy_j"] = 1e-12 * (
            result["total_macs"] * settings["pj_per_mac"]
            + softmax_elements * settings["pj_per_softmax_element"]
            + host_memory_bytes * settings["pj_per_memory_byte"]
            + link_bytes * settings["pj_per_link_byte"]
        )
    return result


PARAMETER_GROUPS = (
    ("mac_per_s", "softmax_elements_per_s", "memory_bytes_per_s", "link_bytes_per_s"),
    ("pj_per_mac", "pj_per_softmax_element", "pj_per_memory_byte", "pj_per_link_byte"),
)
BYTE_WIDTHS = ("kv_bytes_per_element", "weight_bytes_per_element", "link_bytes_per_element")


def validate_attention(config):
    settings = config["host_attention"]
    work = config["workload"]
    cim = work["scope"] in {"ffn_attention", "model_matmuls"}
    if not (cim or settings["enabled"]):
        return
    if settings["enabled"] and work["scope"] not in {"ffn", "ffn_attention"}:
        raise ValueError("host_attention requires workload.scope=ffn or ffn_attention")
    if work["include_attention"] or work["include_lm_head"]:
        raise ValueError("Disable the legacy CIM attention and LM-head paths for host_attention")
    if work["mode"] == "both" and work["seq_len"] != work["context_len"]:
        raise ValueError("Host attention requires equal prompt and initial context lengths")
    if min(work["batch_size"], work["seq_len"], work["context_len"]) < 1 or work["generated_tokens"] < 0:
        raise ValueError("Host attention requires positive batch/prompt/context and nonnegative decode steps")
    if cim and (type(work["attention_query_tile"]) is not int or work["attention_query_tile"] < 1):
        raise ValueError("workload.attention_query_tile must be a positive integer")
    if not settings["enabled"]:
        return
    for key in (("link_bytes_per_element",) if cim else BYTE_WIDTHS):
        if type(settings[key]) is not int or settings[key] < 1:
            raise ValueError(f"host_attention.{key} must be a positive integer")
    for fields in PARAMETER_GROUPS:
        if cim:
            vector = "vector_elements_per_s" if fields[0] == "mac_per_s" else "pj_per_vector_element"
            fields = (vector, *fields[1:])
        values = [settings[key] for key in fields]
        if any(value is not None for value in values):
            if any(
                isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or value <= 0
                for value in values
            ):
                raise ValueError(f"Set all four host_attention parameters to finite positive values: {fields}")
            if not str(settings["provenance"] or "").strip():
                raise ValueError("Describe the calibration or assumptions in host_attention.provenance")


def include_host_attention(config, model, summary):
    settings = config["host_attention"]
    if not settings["enabled"]:
        return
    work = config["workload"]
    cim = work["scope"] == "ffn_attention"
    leakage_power = config["energy"]["chip_leakage_power_w"]
    phases = {}
    for core in summary["phase_summaries"]:
        phase = core["phase"]
        if cim:
            host = estimate_host_non_mac(model, phase, work, settings)
        else:
            host = estimate_attention(
                model, phase, work["seq_len"] if phase == "prefill" else work["context_len"],
                work["generated_tokens"], work["batch_size"], settings
            )
        core_time = core["latency_s"]
        core_energy = core["energy_j"] + leakage_power * core_time
        host_time = host["latency_s"]
        host_energy = host["energy_j"]
        combined_energy = None
        if host_energy is not None and (host_time is not None or not leakage_power):
            combined_energy = core_energy + host_energy + leakage_power * (host_time or 0.0)
        phases[phase] = {
            "attention": host,
            "ffn_latency_s": core["ffn_latency_s"],
            "ffn_energy_j": core["ffn_energy_j"],
            "cim_latency_s": core_time,
            "cim_energy_j": core_energy,
            "cim_attention_macs": core["cim_attention_macs"],
            "cim_attention_mapped_macs": core["cim_attention_mapped_macs"],
            "cim_attention_latency_s": core["cim_attention_latency_s"],
            "cim_attention_dynamic_energy_j": core["cim_attention_dynamic_energy_j"],
            "ffn_plus_attention_latency_s": (
                core_time + host_time if host_time is not None else None
            ),
            "ffn_plus_attention_energy_j": combined_energy,
            "ffn_plus_attention_matrix_ops": core["useful_ops"] + 2 * host["total_macs"],
        }

    def total_if_modeled(key):
        values = [item[key] for item in phases.values()]
        return sum(values) if values and all(value is not None for value in values) else None

    latency = total_if_modeled("ffn_plus_attention_latency_s")
    energy = total_if_modeled("ffn_plus_attention_energy_j")
    ops = sum(item["ffn_plus_attention_matrix_ops"] for item in phases.values())
    summary["host_attention"] = {
        "phases": phases,
        "ffn_plus_attention_latency_s": latency,
        "ffn_plus_attention_energy_j": energy,
        "matrix_ops": ops,
        "matrix_tops": ops / latency / 1e12 if latency else None,
        "matrix_tops_per_w": ops / energy / 1e12 if energy else None,
        "settings": settings,
        "attention_mac_device": "cim" if cim else "host",
        "composition": (
            "serial CIM matmuls, host non-MAC kernels, host buffer staging and host/CIM transfers"
            if cim else "serial FFN, host matmuls, softmax, host memory and host/CIM transfers"
        ),
        "boundary": (
            "Transformer-block estimate through the FFN and attention. Excludes embeddings, "
            "final normalization, LM head, token sampling, external CIM memory timing and runtime."
            if cim else "FFN + attention. Embeddings, LM head, normalization, RoPE, FFN activations, and runtime are outside this boundary."
        ),
    }
