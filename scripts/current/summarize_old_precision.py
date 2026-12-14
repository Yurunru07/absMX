"""Build a resumable CSV from old-scope precision JSON checkpoints."""
from __future__ import annotations

import csv
import json
import math
from argparse import ArgumentParser
from pathlib import Path

MODELS = ("opt-125m", "opt-350m", "opt-1.3b")
DATASET_NAMES = ("wikitext2", "lambada")
EPSILONS = (0.0, *(2.0 ** -power for power in range(8, 3, -1)))
STREAMS = (3, 7, 15, 31)
STREAM_EPSILON = 2.0 ** -6

def check_quality(quality: dict, key: tuple) -> None:
    if (
        quality["samples"] != 8
        or quality["prediction_tokens"] <= 0
        or not math.isfinite(quality["perplexity"])
        or quality["perplexity"] <= 0
        or not math.isfinite(quality["elapsed_s"])
        or quality["elapsed_s"] <= 0
    ):
        raise ValueError(f"Invalid recorded quality for {key}")


def summarize(root: Path, models: tuple[str, ...], require_complete: bool = False) -> None:
    scans = [("efda", epsilon, 7) for epsilon in EPSILONS]
    scans.extend(("stream", STREAM_EPSILON, length) for length in STREAMS)
    expected_rows = [
        (model, dataset, scan, epsilon, length)
        for model in models
        for dataset in DATASET_NAMES
        for scan, epsilon, length in scans
    ]
    expected_keys = {
        (model, dataset, epsilon, length)
        for model, dataset, _, epsilon, length in expected_rows
    }
    records = {}
    for path in sorted(root.glob("opt-*_eps*_L*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        if record["model"] not in models:
            continue
        key = (record["model"], record["dataset"], record["epsilon"], record["stream_length"])
        if key not in expected_keys or key in records:
            raise ValueError(f"Unexpected or duplicate checkpoint {key} in {path}")
        if (
            (record["scope"], record["mode"], record["context_length"]) != ("ffn", "prefill", 1024)
            or (record["dtype"], record["samples"], record["seed"]) != ("float32", 8, 7)
            or record["attention_hardware_errors"] is not False
        ):
            raise ValueError(f"Unexpected evaluation settings in {path}")
        check_quality(record["scheduled_mxint8"], key)
        records[key] = record

    missing = expected_keys - records.keys()
    if require_complete and missing:
        raise ValueError(f"Missing {len(missing)} checkpoints: {sorted(missing)}")

    rows = []
    for model, dataset, scan, epsilon, length in expected_rows:
        key = (model, dataset, epsilon, length)
        if key not in records:
            continue
        record = records[key]
        quality = record["scheduled_mxint8"]
        reference_key = (model, dataset, 0.0, 7)
        if reference_key not in records:
            raise ValueError(f"Missing reference checkpoint {reference_key}")
        reference = records[reference_key]
        baseline = reference["baseline"]
        check_quality(baseline, reference_key)
        baseline_ppl = baseline["perplexity"]
        off_ppl = reference["scheduled_mxint8"]["perplexity"]
        if (
            record["text_sha256"] != reference["text_sha256"]
            or quality["prediction_tokens"] != baseline["prediction_tokens"]
        ):
            raise ValueError(f"Text or token count differs from the reference for {key}")
        rows.append({
            "model": model, "dataset": dataset, "scan": scan,
            "epsilon": epsilon, "stream_length": length,
            "ppl": quality["perplexity"], "baseline_fp32_ppl": baseline_ppl,
            "epsilon_zero_ppl": off_ppl,
            "delta_vs_fp32_percent": 100 * (quality["perplexity"] / baseline_ppl - 1),
            "prediction_tokens": quality["prediction_tokens"], "samples": record["samples"],
            "elapsed_s": quality["elapsed_s"],
        })
    if not rows:
        raise ValueError(f"No precision checkpoints in {root}")
    path = root / "old_scope_precision.csv"
    temporary = path.with_suffix(".csv.part")
    with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)
    print(f"Wrote {path}: {len(records)}/{len(expected_keys)} checkpoints, {len(rows)}/{len(expected_rows)} scan rows", flush=True)


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("results/old_scope_precision"))
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    summarize(args.output_dir, MODELS, args.require_complete)


if __name__ == "__main__":
    main()
