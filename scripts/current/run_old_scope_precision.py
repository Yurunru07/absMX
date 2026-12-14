"""Run the old FFN-only, teacher-forced OPT precision sweeps.

This runner deliberately uses the review bundle's original precision backend.
It keeps attention and the language-model head out of the hardware error path,
and writes one atomic JSON checkpoint per model, dataset, and scan point.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import sys
from pathlib import Path

from summarize_old_precision import EPSILONS, MODELS, STREAMS, STREAM_EPSILON, summarize

PROJECT_ROOT = Path(__file__).resolve().parents[2]
LEGACY_COPY = PROJECT_ROOT / "legacy" / "old_scope"
OLD_ROOT = LEGACY_COPY if LEGACY_COPY.is_dir() else Path(
    "/data/coding/absMX_evaluation_review_bundle_20260723"
)
MODEL_ROOT = Path(os.environ.get("ABSMX_MODEL_ROOT", "/data/models"))
INPUT_ROOT = Path(os.environ.get("ABSMX_INPUT_ROOT", "/data/absmx_inputs"))
sys.path.insert(0, str(OLD_ROOT / "simulator"))

from absmx_simulator.accuracy import run_accuracy  # noqa: E402
from absmx_simulator.config import DEFAULT_CONFIG, validate_config  # noqa: E402
from absmx_simulator.datapaths import apply_preset  # noqa: E402

DATASETS = {
    "wikitext2": PROJECT_ROOT / "traces" / "wikitext2_uniform_8x1024_texts.json",
    "lambada": INPUT_ROOT / "lambada_old_scope.json",
}


def make_config(model: str, text_file: Path, epsilon: float, stream_length: int, run_baseline: bool):
    config = copy.deepcopy(DEFAULT_CONFIG)
    config["meta"] = {
        "name": f"old_scope_{model}_{text_file.stem}_eps{epsilon}_L{stream_length}",
        "description": "Old Table II precision scope, FFN-only teacher-forced scoring",
    }
    config["workload"].update(
        model=model, mode="prefill", scope="ffn", batch_size=1,
        seq_len=1024, context_len=1024, generated_tokens=0,
    )
    config["policy"].update(
        trace_csv=None, group_size_blocks=32,
        admission_rule="budget" if epsilon else "threshold", error_budget=epsilon,
    )
    config["fixed_adc_model"].update(
        transfer_model="paper_sndr_surrogate", mbs_error_enabled=True,
        sc_stream_enabled=True, sc_stream_length=stream_length,
    )
    config["accuracy"].update(
        model_dir=str(MODEL_ROOT / model), text_file=str(text_file),
        max_samples=8, max_length=1024, device="cuda", dtype="float32",
        seed=7, scope="ffn", policy_mode="importance_rules" if epsilon else "default_precision",
        quantize_weights=True, weight_encoding="e8m0", adc_numeric_model="per_digit_fixed6",
        inject_fixed_adc_error=False, weight_importance_reduction="none",
        run_baseline=run_baseline, vector_chunk=16,
    )
    apply_preset(config, "absmx")
    validate_config(config)
    return config


def atomic_json(path: Path, value) -> None:
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def run_point(output: Path, model: str, dataset: str, text_file: Path,
              epsilon: float, stream_length: int, baseline: bool) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"{model}_{dataset}_eps{epsilon!r}_L{stream_length}.json"
    if path.is_file():
        print(f"[resume] {path}", flush=True)
        return json.loads(path.read_text(encoding="utf-8"))
    config = make_config(model, text_file, epsilon, stream_length, baseline)
    print(f"[start] {model}/{dataset} epsilon={epsilon!r} L={stream_length}", flush=True)
    result = run_accuracy(config)
    scheduled = result["scheduled_mxint8"]
    if scheduled.get("samples") != 8 or scheduled["prediction_tokens"] <= 0 or not math.isfinite(scheduled["perplexity"]):
        raise RuntimeError(f"Invalid precision result for {path}")
    record = {
        "model": model, "dataset": dataset, "epsilon": epsilon,
        "stream_length": stream_length, "scope": "ffn", "mode": "prefill",
        "context_length": 1024, "samples": 8, "dtype": "float32", "seed": 7,
        "vector_chunk": config["accuracy"]["vector_chunk"],
        "attention_hardware_errors": False,
        "text_file": str(text_file), "text_sha256": hashlib.sha256(text_file.read_bytes()).hexdigest(),
        "baseline": result.get("baseline"), "scheduled_mxint8": scheduled,
        "comparison": result.get("comparison", {}),
    }
    atomic_json(path, record)
    print(f"[done] {path}: PPL={scheduled['perplexity']:.6g} elapsed={scheduled['elapsed_s']:.1f}s", flush=True)
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    lambada_json = DATASETS["lambada"]
    if not lambada_json.is_file():
        source = INPUT_ROOT / "lambada_original_test.jsonl"
        texts = [json.loads(line)["text"] for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
        lambada_json.write_text(json.dumps({"texts": texts}, ensure_ascii=False), encoding="utf-8")
    for model in args.models:
        for dataset, text_file in DATASETS.items():
            for epsilon in EPSILONS:
                run_point(args.output_dir, model, dataset, text_file, epsilon, 7, epsilon == 0)
            for stream in STREAMS:
                if stream != 7:
                    run_point(args.output_dir, model, dataset, text_file, STREAM_EPSILON, stream, False)
    summarize(args.output_dir, tuple(args.models), require_complete=True)


if __name__ == "__main__":
    main()
