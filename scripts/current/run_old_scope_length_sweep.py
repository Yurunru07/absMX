"""Score four continuation lengths using the original OPT FFN error model."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from run_old_scope_precision import EPSILONS, MODELS, MODEL_ROOT, atomic_json, make_config
from absmx_simulator.accuracy import AccuracyHooks, _load_texts
from absmx_simulator.reporting import write_records_csv

LENGTHS = ((1024, 128), (1024, 512), (128, 512), (128, 1024))
CORPUS = Path("traces/wikitext2_test.txt")


def windows(tokenizer, samples):
    width = 1536
    text = "\n\n".join(_load_texts(CORPUS, None))
    tokens = tokenizer(text, add_special_tokens=False, verbose=False)["input_ids"]
    available = len(tokens) // width
    if not 0 < samples <= available:
        raise ValueError(f"Cannot take {samples} full windows from {available}")
    offsets = [(index * available // samples) * width for index in range(samples)]
    return torch.tensor([tokens[start:start + width] for start in offsets]), offsets


@torch.inference_mode()
def score(model_name, prompt, output, epsilon, inputs, seed):
    config = make_config(model_name, CORPUS, epsilon, 7, False)
    config["fixed_adc_model"]["sc_split_mode"] = "merged_low_bits"
    config["accuracy"]["seed"] = seed
    torch.manual_seed(seed)
    model = AutoModelForCausalLM.from_pretrained(
        config["accuracy"]["model_dir"], local_files_only=True, torch_dtype=torch.float32
    ).to("cuda").eval()
    hooks = AccuracyHooks(config)
    hooks.register(model)
    started = perf_counter()
    nll = 0.0
    try:
        for index, row in enumerate(inputs):
            ids = row[None, :prompt + output].to("cuda")
            inputs_ids = ids[:, :-1]
            logits = model(input_ids=inputs_ids, use_cache=False).logits
            targets = ids[:, prompt:]
            continuation = logits[:, prompt - 1:, :]
            if continuation.shape[1] != output or targets.shape[1] != output:
                raise ValueError("Continuation scoring must include the first and last output tokens")
            nll += F.cross_entropy(
                continuation.flatten(0, 1), targets.flatten(), reduction="sum"
            ).item()
            del logits, continuation
            print(f"[sample] {model_name} {prompt}/{output} epsilon={epsilon} {index+1}/{len(inputs)}", flush=True)
    finally:
        hooks.remove()
    count = output * len(inputs)
    ppl = math.exp(nll / count)
    if not math.isfinite(ppl):
        raise ValueError("Nonfinite continuation PPL")
    return {"ppl": ppl, "mean_nll": nll / count, "prediction_tokens": count,
            "elapsed_s": perf_counter() - started}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--lengths", nargs="+", choices=[f"{p}/{o}" for p,o in LENGTHS])
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--epsilons", type=float, nargs="+", choices=EPSILONS, default=EPSILONS)
    args = parser.parse_args()
    lengths = [tuple(map(int, length.split("/"))) for length in args.lengths] if args.lengths else LENGTHS
    args.output_dir.mkdir(parents=True, exist_ok=True)
    checksum = hashlib.sha256(CORPUS.read_bytes()).hexdigest()
    rows = []
    for model in args.models:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ROOT / model, local_files_only=True)
        inputs, offsets = windows(tokenizer, args.samples)
        for prompt, output in lengths:
            for epsilon in args.epsilons:
                key = {"model": model, "prompt_tokens": prompt, "output_tokens": output,
                       "epsilon": epsilon, "samples": args.samples, "offsets": offsets,
                       "seed": 7, "vector_chunk": 16, "stream_length": 7, "dtype": "float32",
                       "error_scope": "ffn", "sc_split_mode": "merged_low_bits",
                       "input_sha256": checksum}
                path = args.output_dir / f"{model}_{prompt}_{output}_eps{epsilon!r}.json"
                if path.is_file():
                    record = json.loads(path.read_text(encoding="utf-8"))
                    if any(record.get(k) != v for k,v in key.items()) or (
                        record["prediction_tokens"] != output * args.samples
                        or not math.isfinite(record["ppl"]) or record["ppl"] <= 0
                    ):
                        raise ValueError(f"Invalid checkpoint: {path}")
                    print(f"[resume] {path}", flush=True)
                else:
                    print(f"[start] {path}", flush=True)
                    record = {**key, **score(model, prompt, output, epsilon, inputs, key["seed"])}
                    atomic_json(path, record)
                    print(f"[done] {path} PPL={record['ppl']:.6f} elapsed={record['elapsed_s']:.1f}s", flush=True)
                    torch.cuda.empty_cache()
                rows.append(record)
                write_records_csv(args.output_dir / "01_efda_ppl_by_length.csv", rows)


if __name__ == "__main__":
    main()
