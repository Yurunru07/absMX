"""Zero-shot downstream task accuracy under the absMX numeric path.

Supports multiple-choice tasks scored by length-normalized log-likelihood,
which is the standard zero-shot protocol for HellaSwag and MMLU-style
benchmarks.  The same AccuracyHooks used for perplexity are installed, so the
reported accuracy reflects the identical hardware error model.

Datasets are read from local JSON/JSONL files so the run stays offline; see
``load_task`` for the accepted schemas.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import torch


class MultipleChoiceItem:
    """One multiple-choice question with a shared context and N endings."""

    __slots__ = ("context", "choices", "label")

    def __init__(self, context: str, choices: Sequence[str], label: int):
        self.context = context
        self.choices = list(choices)
        self.label = int(label)


def _coerce_label(value: Any, num_choices: int) -> int:
    """Accept integer indices or letter labels (A/B/C/D)."""

    if isinstance(value, bool):
        raise ValueError("Boolean labels are not supported")
    if isinstance(value, int):
        return value
    text = str(value).strip()
    if text.isdigit():
        return int(text)
    if len(text) == 1 and text.upper().isalpha():
        index = ord(text.upper()) - ord("A")
        if 0 <= index < num_choices:
            return index
    raise ValueError(f"Unrecognized answer label: {value!r}")


def _read_records(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Downstream task file not found: {path}")
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    data = json.loads(text)
    if isinstance(data, dict):
        for key in ("data", "items", "questions", "rows"):
            if isinstance(data.get(key), list):
                data = data[key]
                break
    if not isinstance(data, list):
        raise ValueError(
            "Task JSON must be a list, or a dict containing data/items/questions/rows"
        )
    return data


def _clean_hellaswag(value: str) -> str:
    value = value.strip().replace(" [title]", ". ")
    return re.sub(r"\s+", " ", re.sub(r"\[.*?\]", "", value)).strip()


def load_task(path: str | Path, task: str, limit: int) -> List[MultipleChoiceItem]:
    """Load a local multiple-choice dataset.

    HellaSwag records use ``ctx``/``endings``/``label``; MMLU-style records use
    ``question``/``choices``/``answer``.  Both spellings are accepted for
    either task so exported variants keep working.
    """

    records = _read_records(Path(path))
    items: List[MultipleChoiceItem] = []
    for record in records:
        context = (
            record.get("ctx")
            or record.get("context")
            or record.get("question")
            or record.get("query")
            or ""
        )
        choices = (
            record.get("endings")
            or record.get("choices")
            or record.get("options")
            or []
        )
        if task == "hellaswag" and all(key in record for key in ("ctx_a", "ctx_b", "activity_label")):
            context = _clean_hellaswag(
                f"{record['activity_label']}: {record['ctx_a']} {record['ctx_b'].capitalize()}"
            )
            if isinstance(choices, list):
                choices = [_clean_hellaswag(str(choice)) for choice in choices]
        if isinstance(choices, dict):
            choices = [choices[key] for key in sorted(choices)]
        if not context or not isinstance(choices, list) or len(choices) < 2:
            continue
        raw_label = record.get("label", record.get("answer", record.get("gold")))
        if raw_label is None:
            continue
        try:
            label = _coerce_label(raw_label, len(choices))
        except ValueError:
            continue
        if not (0 <= label < len(choices)):
            continue
        items.append(MultipleChoiceItem(str(context), [str(c) for c in choices], label))
        if limit and len(items) >= limit:
            break
    if not items:
        raise ValueError(f"No usable {task} items were loaded from {path}")
    return items


@torch.inference_mode()
def _score_continuation(
    model: torch.nn.Module,
    tokenizer: Any,
    context: str,
    continuation: str,
    device: torch.device,
    max_length: int,
    *,
    full_model: bool = False,
) -> Dict[str, float]:
    """Sum log P(continuation | context) over the continuation tokens only."""

    if full_model:
        context = context.rstrip()
        continuation = " " + continuation.lstrip()
        encoded = tokenizer(context + continuation, return_tensors="pt", return_offsets_mapping=True)
        context_len = sum(end <= len(context) for _, end in encoded["offset_mapping"][0].tolist())
        full_ids = encoded["input_ids"]
        overflow = max(full_ids.shape[1] - max_length, 0)
        if context_len <= overflow or context_len >= full_ids.shape[1]:
            raise ValueError("Context window must include one context token and all continuation tokens")
        input_ids = full_ids[:, overflow:].to(device)
        start = context_len - overflow - 1
        hidden = model.base_model(input_ids=input_ids[:, :-1], use_cache=False).last_hidden_state
        lm_head = model.get_output_embeddings()
        targets = input_ids[:, start + 1:]
        nll = torch.zeros((), dtype=torch.float64, device=device)
        for states, labels in zip(hidden[0, start:].split(64), targets[0].split(64)):
            logits = lm_head(states).float()
            nll += torch.nn.functional.cross_entropy(logits, labels, reduction="sum")
        if not torch.isfinite(nll):
            raise FloatingPointError("Non-finite downstream log likelihood")
        return {"logprob": -float(nll), "tokens": targets.numel()}
    context_ids = tokenizer(context, return_tensors="pt")["input_ids"]
    full_ids = tokenizer(context + continuation, return_tensors="pt")["input_ids"]
    # Truncate from the left so the continuation always stays in the window.
    if full_ids.shape[1] > max_length:
        overflow = full_ids.shape[1] - max_length
        full_ids = full_ids[:, overflow:]
        context_len = max(int(context_ids.shape[1]) - overflow, 1)
    else:
        context_len = int(context_ids.shape[1])
    if full_ids.shape[1] <= context_len:
        return {"logprob": -float("inf"), "tokens": 0}

    input_ids = full_ids.to(device)
    logits = model(input_ids=input_ids, use_cache=False).logits.float()
    # logits[:, t] predicts token t+1.
    log_probs = torch.log_softmax(logits[:, :-1], dim=-1)
    targets = input_ids[:, 1:]
    gathered = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    # Continuation tokens start at index context_len in input_ids, i.e. at
    # index context_len-1 within the shifted target sequence.
    start = max(context_len - 1, 0)
    selected = gathered[0, start:]
    return {"logprob": float(selected.sum().item()), "tokens": int(selected.numel())}


def _evaluate_task(
    model: torch.nn.Module,
    tokenizer: Any,
    items: Sequence[MultipleChoiceItem],
    device: torch.device,
    max_length: int,
    *,
    full_model: bool = False,
    task: str = "",
    checkpoint: Optional[Path] = None,
    protocol: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    from .sensitivity import _write_checkpoint

    correct = 0
    correct_norm = 0
    completed = 0
    elapsed = 0.0
    count = len(items)
    if checkpoint is not None and checkpoint.exists():
        state = json.loads(checkpoint.read_text(encoding="utf-8"))
        if state["protocol"] != protocol:
            raise ValueError(f"Downstream resume settings differ from {checkpoint}")
        completed, correct, correct_norm = (state[key] for key in ("completed", "correct", "correct_norm"))
        elapsed = state["elapsed_s"]
        if not (0 <= correct <= completed <= count and 0 <= correct_norm <= completed
                and math.isfinite(elapsed) and elapsed >= 0):
            raise ValueError(f"Invalid downstream checkpoint: {checkpoint}")
        torch.set_rng_state(torch.tensor(state["cpu_rng"], dtype=torch.uint8))
        if device.type == "cuda":
            torch.cuda.set_rng_state(torch.tensor(state["cuda_rng"], dtype=torch.uint8), device)
        print(f"[resumed] {checkpoint.stem}: {completed}/{count} items", flush=True)
    start = time.perf_counter()
    for index in range(completed, count):
        item = items[index]
        totals: List[float] = []
        norms: List[float] = []
        for choice in item.choices:
            score = _score_continuation(model, tokenizer, item.context, choice, device, max_length,
                                        full_model=full_model)
            totals.append(score["logprob"])
            divisor = len(choice.strip()) if full_model and task == "hellaswag" else score["tokens"]
            norms.append(
                score["logprob"] / divisor if divisor else -float("inf")
            )
        if int(max(range(len(totals)), key=totals.__getitem__)) == item.label:
            correct += 1
        if int(max(range(len(norms)), key=norms.__getitem__)) == item.label:
            correct_norm += 1
        if checkpoint is not None and ((index + 1) % 16 == 0 or index + 1 == count):
            _write_checkpoint(checkpoint, {
                "protocol": protocol, "completed": index + 1, "correct": correct,
                "correct_norm": correct_norm, "elapsed_s": elapsed + time.perf_counter() - start,
                "cpu_rng": torch.get_rng_state().tolist(),
                "cuda_rng": torch.cuda.get_rng_state(device).tolist() if device.type == "cuda" else None,
            })
            if (index + 1) % 256 == 0 or index + 1 == count:
                print(f"[progress] {checkpoint.stem}: {index + 1}/{count} items", flush=True)
    return {
        "items": count,
        "accuracy": correct / count if count else 0.0,
        "accuracy_length_normalized": correct_norm / count if count else 0.0,
        "elapsed_s": elapsed + time.perf_counter() - start,
    }


def run_downstream(config: Dict[str, Any], checkpoint_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Evaluate zero-shot downstream accuracy with and without the absMX path."""

    from .accuracy import AccuracyHooks, _select_device, _select_dtype

    section = config.get("downstream", {})
    tasks = section.get("tasks") or {}
    if not tasks:
        raise ValueError(
            "downstream.tasks must map a task name to a local dataset path, "
            "e.g. {hellaswag: /path/hellaswag_val.jsonl}"
        )
    model_dir = config["accuracy"].get("model_dir")
    if not model_dir:
        raise ValueError("accuracy.model_dir is required for the downstream backend")

    local_cache = Path(__file__).resolve().parent / ".hf_cache"
    os.environ.setdefault("HF_HOME", str(local_cache))
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    from transformers import AutoModelForCausalLM, AutoTokenizer, __version__

    full_model = config["workload"]["scope"] == "model_matmuls"

    seed = int(config["accuracy"]["seed"])
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = _select_device(str(config["accuracy"]["device"]))
    dtype = _select_dtype(str(config["accuracy"]["dtype"]), device)
    max_length = int(section.get("max_length", config["accuracy"]["max_length"]))
    limit = int(section.get("max_items", 0))

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir), local_files_only=True, torch_dtype=dtype,
        **({"attn_implementation": "eager"} if full_model else {}),
    )
    model.to(device)
    model.eval()

    loaded = {
        name: load_task(path, name, limit) for name, path in tasks.items()
    }
    if full_model:
        from .sensitivity import PhaseHooks, SweepPoint, _check_geometry, _weight_files, point_config, prepare_weights

        _check_geometry(model.config, config)
        ideal = SweepPoint("efda_only", 0.0, 0)
        full = SweepPoint("combined", config["policy"]["error_budget"],
                          config["fixed_adc_model"]["sc_stream_length"])
        resume_protocol = {}
        if checkpoint_dir is not None:
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            model_path = Path(model_dir)
            resume_protocol = {
                "configuration_sha256": hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest(),
                "model_config_sha256": hashlib.sha256((model_path / "config.json").read_bytes()).hexdigest(),
                "weights": [[file.name, file.stat().st_size, file.stat().st_mtime_ns]
                            for file in _weight_files(model_path)],
                "dataset_sha256": {name: hashlib.sha256(Path(path).read_bytes()).hexdigest()
                                   for name, path in tasks.items()},
                "torch": str(torch.__version__), "transformers": __version__,
                "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                "source_sha256": {file.name: hashlib.sha256(file.read_bytes()).hexdigest()
                                  for file in sorted(Path(__file__).parent.glob("*.py"))},
                "tokenizer_sha256": {file.name: hashlib.sha256(file.read_bytes()).hexdigest()
                                     for file in sorted(model_path.glob("*"))
                                     if file.name in {"tokenizer.json", "tokenizer_config.json", "merges.txt",
                                                      "vocab.json", "special_tokens_map.json"}},
            }
        with torch.inference_mode():
            weights = prepare_weights(model, config["hardware"]["mx_block_size"], True)
            evaluations = []
            for variant, point in (("ideal_mxint8", ideal), ("absmx", full)):
                torch.manual_seed(seed)
                hooks = PhaseHooks(point_config(config, point), weights, seed)
                with hooks.installed():
                    evaluations.append({
                        name: _evaluate_task(
                            model, tokenizer, items, device, max_length, full_model=True, task=name,
                            checkpoint=checkpoint_dir / f"{name}_{variant}.json" if checkpoint_dir else None,
                            protocol={**resume_protocol, "task": name, "variant": variant, "items": len(items)},
                        )
                        for name, items in loaded.items()
                    })
        return {
            "backend": "all_model_matmuls_downstream",
            "model": config["workload"]["model"], "model_dir_name": Path(model_dir).name,
            "device": str(device), "dtype": str(dtype), "seed": seed, "max_length": max_length,
            "scoring": "zero-shot log likelihood, HellaSwag acc_norm by continuation character length",
            "tasks": sorted(loaded), "baseline": evaluations[0], "scheduled_mxint8": evaluations[1],
            "baseline_kind": "ideal_mxint8", "scheduled_kind": "absmx",
            "epsilon": full.epsilon, "sc_stream_length": full.stream_length,
            "attention_hardware_errors": config["fixed_adc_model"]["attention_hardware_errors"],
        }

    baseline: Dict[str, Any] = {}
    if bool(section.get("run_baseline", config["accuracy"]["run_baseline"])):
        for name, items in loaded.items():
            baseline[name] = _evaluate_task(
                model, tokenizer, items, device, max_length
            )

    hooks = AccuracyHooks(config)
    hooks.register(model)
    try:
        scheduled = {
            name: _evaluate_task(model, tokenizer, items, device, max_length)
            for name, items in loaded.items()
        }
    finally:
        hooks.remove()

    comparison: Dict[str, Any] = {}
    for name, result in scheduled.items():
        if name in baseline:
            comparison[name] = {
                "absolute_accuracy_delta": (
                    result["accuracy"] - baseline[name]["accuracy"]
                ),
                "absolute_accuracy_delta_length_normalized": (
                    result["accuracy_length_normalized"]
                    - baseline[name]["accuracy_length_normalized"]
                ),
            }

    return {
        "backend": "local_model_downstream",
        "model_dir_name": Path(str(model_dir)).name,
        "device": str(device),
        "dtype": str(dtype).replace("torch.", ""),
        "seed": seed,
        "max_length": max_length,
        "max_items": limit,
        "scoring": "zero-shot multiple choice by summed and length-normalized log-likelihood",
        "tasks": sorted(loaded),
        "baseline": baseline,
        "scheduled_mxint8": scheduled,
        "comparison": comparison,
        "scheduler_stats": hooks.stats(),
    }
