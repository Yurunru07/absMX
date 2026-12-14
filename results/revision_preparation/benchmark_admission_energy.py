"""Time BF16-activation admission counts for estimating energy collection time."""
from collections import defaultdict
from pathlib import Path
from time import perf_counter
import argparse
import gc
import json
import os

import torch
import torch.nn.functional as F
from torch.overrides import TorchFunctionMode
from transformers import AutoModelForCausalLM, AutoTokenizer

from absmx_simulator.accuracy import _load_texts
from absmx_simulator.cim_attention_numeric import projection_kind
from absmx_simulator.config import load_config
from absmx_simulator.numeric import mode_maps_from_importance
from absmx_simulator.scheduler import Policy
from absmx_simulator.sensitivity import DEFAULT_EPSILONS, _check_geometry, token_windows

BLOCK = 32
GROUP = 32
BUDGET = 2 ** -6
CAP = 2_000_000


def exponent(maximum):
    return torch.ceil(torch.log2(maximum.clamp_min(1e-38))).to(torch.int32).clamp(-127, 127)


def block_exponents(data):
    padding = (-data.shape[-1]) % BLOCK
    if padding:
        data = F.pad(data, (0, padding))
    maximum = data.unflatten(-1, (-1, BLOCK)).abs().amax(dim=-1)
    return exponent(maximum.float())


def count_blocks(combined, valid_outputs=None, budgets=(BUDGET,)):
    """Return per-row counts before applying the phase tally."""
    original_blocks = combined.shape[-1]
    components = combined.split(GROUP, dim=-1) if original_blocks <= GROUP else ()
    full_groups = original_blocks // GROUP
    if full_groups:
        boundary = full_groups * GROUP
        components = (combined[..., :boundary].unflatten(-1, (full_groups, GROUP)),)
        if boundary != original_blocks:
            components += (combined[..., boundary:],)
    skipped = combined.new_zeros((*combined.shape[:-1], len(budgets)), dtype=torch.int32)
    for part in components:
        gap = part.amax(dim=-1, keepdim=True) - part
        gap = gap.sort(dim=-1, descending=True).values
        prefix = torch.exp2(-gap.float()).cumsum(dim=-1)
        valid = gap < 1024
        for j, budget in enumerate(budgets):
            count = ((prefix <= budget) & valid).sum(dim=-1, dtype=torch.int32)
            if count.ndim == skipped.ndim:
                count = count.sum(dim=-1, dtype=torch.int32)
            skipped[..., j] += count
    if valid_outputs is not None:
        skipped.masked_fill_(~valid_outputs.unsqueeze(-1), 0)
    return skipped.flatten(1, -2).sum(1)


def slices(rows, outputs, blocks):
    stride = max(1, min(64, CAP // (outputs * blocks)))
    for start in range(0, rows, stride):
        yield slice(start, min(rows, start + stride))


class Counts:
    def __init__(self, prompt, length, device, tile, budgets=(BUDGET,)):
        self.prompt = prompt
        self.tile = tile
        self.budgets = budgets
        self.visible = torch.arange(1, length + 1, device=device)
        self.visible[:prompt] = ((self.visible[:prompt] + tile - 1) // tile * tile).clamp(max=prompt)
        self.counts = defaultdict(lambda: 0)
        self.weights = {}

    def add(self, kind, start, totals, skipped):
        end = start + skipped.shape[0]
        cut = min(end, max(start, self.prompt)) - start
        for phase, region in (("prefill", slice(0, cut)), ("decode", slice(cut, None))):
            self.counts[phase, kind, "total"] += totals[region].sum()
            self.counts[phase, kind, "rejected"] += skipped[region].sum(dim=0)

    def linear(self, kind, data, weights):
        a = block_exponents(data.reshape(-1, data.shape[-1]))
        shape = a.shape[0], weights.shape[0], weights.shape[1]
        counts = []
        for chunk in slices(*shape):
            combo = a[chunk, None, :] + weights[None, :, :]
            counts.append(count_blocks(combo, budgets=self.budgets))
        skipped = torch.cat(counts)
        totals = torch.full_like(skipped[:, 0], shape[1] * shape[2])
        if kind == "lm_head":
            self.add(kind, self.prompt-1, totals, skipped)
        else:
            self.add(kind, 0, totals, skipped)

    def qk(self, left, right, groups):
        heads, rows, depth = left.shape
        keys = right.shape[-1]
        a = block_exponents(left).reshape(-1, groups, rows, depth // BLOCK)
        w = block_exponents(right[::groups].transpose(-1, -2))
        key_index = torch.arange(keys, device=left.device)
        for chunk in slices(rows, groups * keys, depth // BLOCK):
            visible = self.visible[chunk]
            t = (visible * (heads * (depth // BLOCK))).to(torch.int64)
            r = t.new_zeros((len(t), len(self.budgets)))
            for query, weight in zip(a, w):
                e = query[:, chunk, :].transpose(0, 1)[:, :, None, :] + weight[None, None, :, :]
                mask = key_index[None, None, :] < visible[:, None, None]
                r += count_blocks(e, mask, self.budgets)
            self.add("qk", chunk.start, t, r)

    def pv(self, left, right, groups):
        heads, rows, keys = left.shape
        depth = right.shape[-1]
        max_blocks = (keys + BLOCK - 1) // BLOCK
        probs = block_exponents(left).reshape(-1, groups, rows, max_blocks)
        # For the last partially visible block, only the first visible values
        # determine the weight exponent. Other blocks reuse their full exponent.
        values = right[::groups].transpose(-1, -2).float().abs()
        values = F.pad(values, (0, max_blocks * BLOCK - keys))
        values = values.unflatten(-1, (max_blocks, BLOCK))
        prefixes = exponent(values.cummax(dim=-1).values)
        full = prefixes[..., -1]
        block_index = torch.arange(max_blocks, device=left.device)
        for chunk in slices(rows, groups * depth, max_blocks):
            visible = self.visible[chunk]
            last = (visible - 1) // BLOCK
            intra = (visible - 1) % BLOCK
            t = ((last + 1) * (heads * depth)).to(torch.int64)
            r = t.new_zeros((len(t), len(self.budgets)))
            for a, b, partial in zip(probs, full, prefixes):
                prefix = partial[:, last, intra].transpose(0, 1)
                index = block_index[None, None, :]
                weight = torch.where(index == last[:, None, None], prefix[..., None], b[None])
                e = a[:, chunk, :].transpose(0, 1)[:, :, None, :] + weight[:, None]
                e.masked_fill_(index[:, None, :, :] > last[:, None, None, None], -4096)
                r += count_blocks(e, budgets=self.budgets)
            self.add("pv", chunk.start, t, r)


class AttentionProbe(TorchFunctionMode):
    def __init__(self, counter, groups):
        self.counter = counter
        self.groups = groups
        self.calls = 0

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func in (torch.bmm, torch.matmul, torch.Tensor.matmul, torch.Tensor.__matmul__):
            left, right = args
            self.calls += 1
            left, right = left.flatten(0, -3), right.flatten(0, -3)
            if self.calls == 1:
                self.counter.qk(left, right, self.groups)
            elif self.calls == 2:
                self.counter.pv(left, right, self.groups)
            else:
                raise RuntimeError("Unexpected third attention matrix product")
        return func(*args, **(kwargs or {}))


@torch.inference_mode()
def verify(device):
    policy = Policy({"group_size_blocks": GROUP, "admission_rule": "budget", "error_budget": BUDGET})
    for groups in (1, 3):
        for length, prompt in ((17, 7), (67, 32), (1087, 1024)):
            heads, depth = groups * 2, 64
            length = min(length, 1087)
            counter = Counts(prompt, length, device, 64)
            q = torch.randn(heads, length, depth, device=device)
            keys = torch.randn(2, depth, length, device=device).repeat_interleave(groups, dim=0)
            v = torch.randn(2, length, depth, device=device).repeat_interleave(groups, dim=0)
            p = torch.rand(heads, length, length, device=device)
            key = torch.arange(length, device=device)
            p.masked_fill_(key[None, :] >= key[:, None] + 1, 0)
            counter.qk(q, keys, groups)
            counter.pv(p, v, groups)
            for kind, x, w in (("qk",q,keys),("pv",p,v)):
                for phase, start, stop in (("prefill",0,prompt),("decode",prompt,length)):
                    tested = [j for j in (start, min(start+1,stop-1), stop-1)]
                    if length <= 67:
                        tested = list(range(start,stop))
                    reference = 0
                    subset = Counts(prompt, length, device, 64)
                    actual_total = 0
                    for j in tested:
                        visible = int(counter.visible[j])
                        for head in range(heads):
                            if kind == "qk":
                                inp, operand = x[head,j:j+1], w[head,:,:visible].T
                            else:
                                inp, operand = x[head,j:j+1,:visible], w[head,:visible].T
                            ae, we = block_exponents(inp), block_exponents(operand)
                            precision, _, _ = mode_maps_from_importance(ae, we, policy)
                            inferred = int(count_blocks(ae[:,None,:] + we[None,:,:]))
                            rejected = int((precision == 0).sum())
                            assert inferred == rejected
                            reference += rejected
                            actual_total += precision.numel()
                    if length <= 67:
                        assert int(counter.counts[phase, kind, "rejected"]) == reference, (kind, phase)
                        assert int(counter.counts[phase, kind, "total"]) == actual_total, (kind, phase)
    print("Admission counters checked against existing EFDA for QK/PV and grouped-query attention.", flush=True)


@torch.inference_mode()
def benchmark(name, lengths, samples, destination, budgets, config_path):
    device = torch.device("cuda")
    config = load_config(config_path)
    config["workload"]["model"] = name
    model_dir = Path(os.environ.get("ABSMX_MODEL_ROOT", "/data/models")) / name
    started = perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, torch_dtype=torch.bfloat16, attn_implementation="eager", local_files_only=True
    ).to(device).eval()
    _check_geometry(model.config, config)
    texts = _load_texts("traces/wikitext2_test.txt", None)
    windows, offsets = token_windows(tokenizer, texts, 1536, samples)
    weights = {
        key: torch.cat([block_exponents(rows) for rows in module.weight.split(1024)])
        for key, module in model.named_modules()
        if isinstance(module, torch.nn.Linear) and projection_kind(key)
    }
    torch.cuda.synchronize()
    print(f"{name} load + weight exponents {perf_counter()-started:.2f}s, offsets {offsets}", flush=True)
    for prompt, output in lengths:
        started = perf_counter()
        torch.cuda.reset_peak_memory_stats()
        totals = defaultdict(int)
        for row in windows:
            ids = row[None,:prompt+output-1].to(device)
            counter = Counts(prompt, ids.shape[1], device, config["workload"]["attention_query_tile"], budgets)
            for key, module in model.named_modules():
                kind = projection_kind(key)
                if key in weights and kind != "lm_head":
                    def observe(_module, args, kind=kind, weight=weights[key]):
                        counter.linear(kind, args[0], weight)
                    counter.weights[key] = module.register_forward_pre_hook(observe)
                if key.endswith(".self_attn"):
                    original = module.forward
                    def attention(*args, original=original,
                                  groups=getattr(module, "num_key_value_groups", 1), **kwargs):
                        with AttentionProbe(counter, groups) as probe:
                            result = original(*args, **kwargs)
                        if probe.calls != 2:
                            raise RuntimeError(f"Expected QK and PV, observed {probe.calls} calls")
                        return result
                    module.forward = attention
                    counter.weights[key] = module, original
            try:
                hidden = model.base_model(input_ids=ids, use_cache=False).last_hidden_state
                counter.linear("lm_head", hidden[:, prompt-1:], weights["lm_head"])
            finally:
                for value in counter.weights.values():
                    if isinstance(value, tuple):
                        value[0].forward = value[1]
                    else:
                        value.remove()
            for (phase, kind, metric), value in counter.counts.items():
                if metric == "total":
                    for budget in budgets:
                        totals[budget, phase, kind, metric] += int(value)
                else:
                    for budget, rejected in zip(budgets, value.tolist()):
                        totals[budget, phase, kind, metric] += rejected
        torch.cuda.synchronize()
        elapsed = perf_counter()-started
        peak = torch.cuda.max_memory_allocated()/2**30
        for budget in budgets:
            assert all((budget, phase, kind, "total") in totals
                       for phase in ("prefill", "decode") for kind in ("qk", "pv", "lm_head", "fc1", "fc2"))
        print(f"{name} {prompt}/{output} {samples} sample(s): {elapsed:.2f}s, {peak:.2f} GiB", flush=True)
        with destination.open("a") as file:
            for epsilon in (0.0, *budgets):
                blocks = {
                    "/".join((phase, kind, metric)): 0 if epsilon == 0.0 and metric == "rejected" else value
                    for (budget, phase, kind, metric), value in totals.items()
                    if budget == (epsilon or budgets[0])
                }
                json.dump({"model":name,"prompt":prompt,"output":output,"samples":samples,
                           "epsilon":epsilon,"offsets":offsets,"elapsed_s":elapsed,"peak_gib":peak,
                           "blocks": blocks}, file)
                file.write("\n")
    del model
    gc.collect()
    torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--lengths", nargs="+", default=["1024/512"])
    parser.add_argument("--samples", type=int, default=1)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--config", default="configs/review_candidates/revision_formal.yaml")
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        verify(torch.device("cuda"))
    lengths = [tuple(map(int, value.split("/"))) for value in args.lengths]
    budgets = tuple(e for e in DEFAULT_EPSILONS if e > 0) if args.sweep else (BUDGET,)
    completed = defaultdict(set)
    if args.destination.exists():
        for line in args.destination.read_text().splitlines():
            row = json.loads(line)
            if row["samples"] != args.samples:
                raise ValueError("Checkpoint sample count differs from requested samples")
            completed[row["model"], row["prompt"], row["output"]].add(row["epsilon"])
    for name in args.models:
        pending = [length for length in lengths if not completed[(name, *length)]]
        for length in lengths:
            existing = completed[(name, *length)]
            if existing and existing != {0.0, *budgets}:
                raise ValueError(f"Incomplete checkpoint group for {name} {length}")
        if pending:
            benchmark(name, pending, args.samples, args.destination, budgets, args.config)


if __name__ == "__main__":
    main()
