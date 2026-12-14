"""Interpose the two eager-attention matmuls while retaining HF cache and masks."""

import torch
from torch.overrides import TorchFunctionMode

from .numeric import mxint8_integer_quantize


ATTENTION_MATMUL_KINDS = frozenset({
    "q_projection", "k_projection", "v_projection", "output_projection", "qk", "pv",
})


def projection_kind(name):
    leaf = name.rsplit(".", 1)[-1]
    return {
        "fc1": "fc1", "gate_proj": "fc1", "up_proj": "fc1",
        "fc2": "fc2", "down_proj": "fc2",
        "q_proj": "q_projection", "k_proj": "k_projection",
        "v_proj": "v_projection", "o_proj": "output_projection",
        "out_proj": "output_projection", "lm_head": "lm_head",
        "project_in": "project_in", "project_out": "project_out",
    }.get(leaf)


class AttentionMatmuls(TorchFunctionMode):
    def __init__(self, engine, query_group):
        self.engine = engine
        self.query_group = query_group
        self.calls = 0

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func not in (torch.bmm, torch.matmul, torch.Tensor.matmul, torch.Tensor.__matmul__):
            return func(*args, **kwargs)
        left, right = args
        if left.ndim not in (3, 4) or left.shape[:-2] != right.shape[:-2]:
            raise RuntimeError("Unexpected eager-attention matrix shapes")
        self.calls += 1
        if self.calls > 2:
            raise RuntimeError("Unexpected third attention matmul")
        kind = "qk" if self.calls == 1 else "pv"
        queries = left.shape[-2]
        keys = right.shape[-1] if kind == "qk" else right.shape[-2]
        tile = self.engine.config["workload"]["attention_query_tile"]
        previous = keys - queries
        if previous < 0 or left.shape[-3] % self.query_group:
            raise RuntimeError("Unexpected attention context or head grouping")
        heads = left.flatten(0, -3).unflatten(0, (-1, self.query_group))
        operands = right.flatten(0, -3)[::self.query_group]
        output = []
        for a, b in zip(heads, operands):
            slabs = []
            for start in range(0, queries, tile):
                end = min(start + tile, queries)
                visible = previous + end
                if kind == "qk":
                    x, weight = a[:, start:end], b[:, :visible].T
                else:
                    x, weight = a[:, start:end, :visible], b[:visible].T
                q, exponents, scales, _ = mxint8_integer_quantize(weight, self.engine.block_size)
                result = self.engine.matmul(kind, x.flatten(0, 1), q, scales, exponents)
                result = result.unflatten(0, (self.query_group, end - start))
                if kind == "qk":
                    result = torch.nn.functional.pad(result, (0, keys - visible))
                slabs.append(result)
            output.append(torch.cat(slabs, dim=1))
        return torch.stack(output).reshape(*left.shape[:-1], right.shape[-1])
