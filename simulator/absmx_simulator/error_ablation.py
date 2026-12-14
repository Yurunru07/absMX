"""Table II full-sequence PPL with the revision's matrix-multiply backend."""

import hashlib
import json
import math
import time
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.nn.functional as F

from .accuracy import _load_texts, _select_device
from .sensitivity import (
    PhaseHooks, SweepPoint, _check_geometry, _weight_files, _write_checkpoint,
    point_config, prepare_weights,
)

CONTEXT_LIMIT = 1024
DATASETS = ("wikitext2", "lambada")
EPSILON = 2 ** -6
STREAM_LENGTH = 7
VARIANTS = {
    "bf16": None,
    "ideal_mxint8": SweepPoint("efda_only", 0.0, 0),
    "efda_only": SweepPoint("efda_only", EPSILON, 0),
    "sc_only": SweepPoint("sc_only", 0.0, STREAM_LENGTH),
    "macro_only": SweepPoint("combined", 0.0, 0),
    "all_errors": SweepPoint("combined", EPSILON, STREAM_LENGTH),
}


def score_sequences(model, sequences, seed):
    """Score every next-token target and bound vocabulary-logit memory."""
    device = next(model.parameters()).device
    lm_head = model.get_output_embeddings()
    total_nll = torch.zeros((), device=device, dtype=torch.float64)
    start = time.perf_counter()
    for index, row in enumerate(sequences):
        torch.manual_seed(seed + index)
        ids = row.unsqueeze(0).to(device)
        hidden = model.base_model(input_ids=ids[:, :-1], use_cache=False).last_hidden_state[0]
        for block, targets in zip(hidden.split(64), ids[0, 1:].split(64)):
            total_nll += F.cross_entropy(lm_head(block).float(), targets, reduction="sum")
    count = sum(row.numel() - 1 for row in sequences)
    mean_nll = float(total_nll) / count
    if not math.isfinite(mean_nll):
        raise FloatingPointError("Non-finite Table II NLL")
    return {
        "ppl": math.exp(mean_nll), "mean_nll": mean_nll, "prediction_tokens": count,
        "elapsed_s": time.perf_counter() - start,
    }


def run_error_ablation(config, datasets, output):
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, __version__

    accuracy = config["accuracy"]
    device = _select_device(accuracy["device"])
    if device.type == "cuda" and not torch.cuda.is_bf16_supported():
        raise ValueError("Table II requires BF16 support")
    checkpoint = Path(accuracy["model_dir"])
    files = _weight_files(checkpoint)
    actual = AutoConfig.from_pretrained(checkpoint, local_files_only=True)
    _check_geometry(actual, config)
    context = getattr(actual, "max_position_embeddings", CONTEXT_LIMIT)
    if context < CONTEXT_LIMIT:
        raise ValueError(f"Model context {context} is below {CONTEXT_LIMIT}")
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    samples = int(accuracy["max_samples"])
    seed = int(accuracy["seed"])
    attention_errors = config["fixed_adc_model"]["attention_hardware_errors"]
    model = weights = None
    for dataset, source in datasets.items():
        text = _load_texts(source, None)
        sequences = []
        for item in text:
            ids = tokenizer(item, truncation=True, max_length=CONTEXT_LIMIT, return_tensors="pt")["input_ids"][0]
            if ids.numel() >= 2:
                sequences.append(ids)
            if len(sequences) == samples:
                break
        if len(sequences) != samples:
            raise ValueError(f"{source}: requested {samples} usable texts, found {len(sequences)}")
        metadata = {
            "model": config["workload"]["model"], "dataset": dataset, "samples": samples,
            "context_length": CONTEXT_LIMIT, "sequence_lengths": [ids.numel() for ids in sequences],
            "prediction_tokens": sum(ids.numel() - 1 for ids in sequences),
            "scoring": "full-sequence next-token PPL", "dtype": "bfloat16", "seed": seed,
            "attention_hardware_errors": attention_errors, "device": str(device),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "torch": str(torch.__version__), "transformers": __version__,
            "dataset_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "model_config_sha256": hashlib.sha256((checkpoint / "config.json").read_bytes()).hexdigest(),
            "tokens_sha256": hashlib.sha256(json.dumps([ids.tolist() for ids in sequences]).encode()).hexdigest(),
            "configuration_sha256": hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest(),
            "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in sorted(Path(__file__).parent.glob("*.py"))},
            "weights": [[p.name, p.stat().st_size, p.stat().st_mtime_ns] for p in files],
        }
        folder = output / dataset
        folder.mkdir(parents=True, exist_ok=True)
        protocol = folder / "protocol.json"
        if protocol.exists():
            if json.loads(protocol.read_text(encoding="utf-8")) != metadata:
                raise ValueError(f"Table II resume settings differ from {protocol}; use a new output directory")
        else:
            _write_checkpoint(protocol, metadata)

        for variant, point in VARIANTS.items():
            path = folder / f"{variant}.json"
            if path.exists():
                read_ablation(path, metadata, variant)
                print(f"[resumed] {metadata['model']}/{dataset}/{variant}", flush=True)
                continue
            if model is None:
                model = AutoModelForCausalLM.from_pretrained(
                    checkpoint, local_files_only=True, torch_dtype=torch.bfloat16,
                    attn_implementation="eager",
                ).to(device).eval()
            hooks = None
            with torch.inference_mode():
                if point is not None:
                    if weights is None:
                        weights = prepare_weights(model, config["hardware"]["mx_block_size"], True)
                    hooks = PhaseHooks(point_config(config, point), weights, seed)
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                with hooks.installed() if hooks else nullcontext():
                    quality = score_sequences(model, sequences, seed)
                schedule = hooks.summary() if hooks else {}
            if not all(item["budget_respected"] for item in schedule.values()):
                raise RuntimeError("Observed a rejection group exceeding the EFDA budget")
            _write_checkpoint(path, {
                **metadata, **quality, "variant": variant, "scheduler": schedule,
                "cuda_peak_allocated_bytes": (torch.cuda.max_memory_allocated(device)
                                              if device.type == "cuda" else None),
            })
            print(f"[done] {metadata['model']}/{dataset}/{variant}: PPL={quality['ppl']:.6g}", flush=True)


def read_ablation(path, protocol, variant):
    result = json.loads(path.read_text(encoding="utf-8"))
    if (any(result.get(key) != value for key, value in protocol.items()) or
            result.get("variant") != variant or not math.isfinite(result["ppl"]) or result["ppl"] < 1):
        raise ValueError(f"Invalid Table II checkpoint: {path}")
    return result


def ablation_rows(root, models, attention_errors):
    """Return one row per PPL and one wide row per model for the paper."""
    rows, wide = [], []
    for model in models:
        model_row = {"model": model, "context_length": CONTEXT_LIMIT,
                     "attention_hardware_errors": attention_errors}
        model_row.update({f"{variant}_{dataset}_ppl": None
                          for variant in VARIANTS for dataset in DATASETS})
        for dataset in DATASETS:
            directory = root / model / "table_ii" / dataset
            path = directory / "protocol.json"
            protocol = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
            if protocol and (protocol.get("model") != model or protocol.get("dataset") != dataset or
                             protocol.get("context_length") != CONTEXT_LIMIT or
                             protocol.get("attention_hardware_errors") != attention_errors):
                raise ValueError(f"Incompatible Table II protocol: {path}")
            baseline = None
            for variant, point in VARIANTS.items():
                record = directory / f"{variant}.json"
                result = read_ablation(record, protocol, variant) if protocol and record.is_file() else {}
                ppl = result.get("ppl")
                if variant == "bf16":
                    baseline = ppl
                delta = 100 * (ppl / baseline - 1) if ppl is not None and baseline is not None else None
                model_row[f"{variant}_{dataset}_ppl"] = ppl
                if variant == "all_errors":
                    model_row[f"{dataset}_all_errors_delta_pct_vs_bf16"] = delta
                rows.append({
                    "model": model, "dataset": dataset, "context_length": CONTEXT_LIMIT, "variant": variant,
                    "ppl": ppl, "delta_pct_vs_bf16": delta, "mean_nll": result.get("mean_nll"),
                    "samples": result.get("samples"), "prediction_tokens": result.get("prediction_tokens"),
                    "max_effective_context": max(result["sequence_lengths"]) if result else None,
                    "dataset_sha256": result.get("dataset_sha256"), "tokens_sha256": result.get("tokens_sha256"),
                    "seed": result.get("seed"), "epsilon": point.epsilon if point else 0.0,
                    "stream_length": point.stream_length if point else 0,
                    "attention_hardware_errors": attention_errors and variant in {"sc_only", "macro_only", "all_errors"},
                })
        wide.append(model_row)
    return rows, wide
