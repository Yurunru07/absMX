"""Validate the complete IEEE IoT-J revision CSV delivery."""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
from collections import Counter
from pathlib import Path

MODELS = ("opt-125m", "opt-350m", "opt-1.3b", "qwen3-4b", "qwen3-8b")
LENGTHS = ((1024, 128), (1024, 512), (128, 512), (128, 1024))
REQUESTS = [(model, *length) for model, length in itertools.product(MODELS, LENGTHS)]
PHASES = ("prefill", "decode")
EPSILONS = (0., *(2. ** -i for i in range(8, 3, -1)))
EPSILON = 2. ** -6
STREAMS = (3, 7, 15, 31)
BASE = ("model", "prompt_tokens", "output_tokens")
DATASETS = ("wikitext2", "lambada")
VARIANTS = ("bf16", "ideal_mxint8", "efda_only", "sc_only", "macro_only", "all_errors")
SYSTEMS = ("absmx", "a-mx", "b-mx", "cambricon-cim")
INCREMENTS = ("a-mx", "efac", "hybrid", "absmx")
COMPONENTS = ("CIM macro", "EFAC", "HSAA", "Bias & accumulation", "Data movement", "Leakage")
TASK_VARIANTS = ("ideal_mxint8", "absmx")
TASK_ITEMS = 10042
COUNTS = {
    "01_efda": 120, "02_stream": 80, "03_hellaswag": 10, "04_energy_efficiency": 160,
    "05_incremental": 160, "06_energy_breakdown": 240, "07_table_ii": 60, "07_table_ii_wide": 5,
}


def read_table(root, name, fields, expected, errors):
    path = root / f"{name}.csv"
    rows = {}
    try:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if len(set(reader.fieldnames or ())) != len(reader.fieldnames or ()):
                errors.append(f"{name}: duplicate column names")
            raw = list(reader)
    except OSError as error:
        errors.append(str(error))
        return rows

    if len(raw) != COUNTS[name]:
        errors.append(f"{name}: {len(raw)} rows, expected {COUNTS[name]}")
    for line, row in enumerate(raw, start=2):
        try:
            key = tuple(
                int(row[field]) if field in {"prompt_tokens", "output_tokens", "stream_length"}
                else float(row[field]) if field == "epsilon" else row[field]
                for field in fields
            )
        except (KeyError, ValueError, TypeError) as error:
            errors.append(f"{name}:{line}: invalid key: {error}")
            continue
        if key in rows:
            errors.append(f"{name}:{line}: duplicate key {key}")
        rows[key] = row
    expected = set(expected)
    for key in sorted(expected - rows.keys()):
        errors.append(f"{name}: missing {key}")
    for key in sorted(rows.keys() - expected, key=repr):
        errors.append(f"{name}: unexpected {key}")
    return rows


def validate(root, hellaswag, wikitext, lambada):
    errors = []

    def require(condition, context, detail):
        if not condition:
            errors.append(f"{context}: {detail}")

    def number(row, field, context, low=0, high=math.inf):
        try:
            value = float(row[field])
        except (KeyError, ValueError, TypeError):
            value = math.nan
        if math.isfinite(value) and low <= value <= high:
            return value
        errors.append(f"{context}: invalid {field}")
        return math.nan

    def same(actual, expected, context, detail):
        require(math.isclose(actual, expected, rel_tol=1e-8, abs_tol=1e-10), context, detail)

    def flag(row, field, expected, context):
        require(row.get(field) == str(expected), context, f"{field} must be {expected}")

    for name, conditions, reference in (
        ("01_efda", [(eps, 7) for eps in EPSILONS], (0., 7)),
        ("02_stream", [(EPSILON, stream) for stream in STREAMS], (EPSILON, 7)),
    ):
        rows = read_table(root, name, (*BASE, "epsilon", "stream_length"),
                          ((*request, *case) for request, case in itertools.product(REQUESTS, conditions)), errors)
        for key, row in rows.items():
            context = (name, *key)
            _, _, output, eps, _ = key
            require(number(row, "samples", context) == 4, context, "expected four samples")
            require(number(row, "prediction_tokens", context) == output * 4, context, "incorrect scoring token count")
            number(row, "ppl", context, 1)
            number(row, "ppl_delta_percent", context, -100)
            require(number(row, "seed", context) == 7, context, "unexpected seed")
            number(row, "adc_conversion_clocks", context, 1)
            flag(row, "attention_hardware_errors", False, context)
            flag(row, "external_memory_energy_modeled", False, context)
            flag(row, "efda_enabled", eps > 0, context)
            require(row.get("energy_status") == "analytic_estimate" and bool(row.get("energy_provenance")),
                    context, "missing energy calibration")
            baseline = rows.get((*key[:3], *reference), {})
            reference_ppl = number(baseline, "ppl", context, 1)
            if reference_ppl >= 1:
                same(number(row, "ppl_delta_percent", context, -100),
                     100 * (number(row, "ppl", context, 1) / reference_ppl - 1),
                     context, "incorrect PPL change")
            for scope in ("request", *PHASES):
                for field in ("tops_per_w", "energy_j", "latency_s", "data_movement_j", "ops",
                              "external_transfer_bits", "chip_sram_bits", "tile_reg_bits", "ee_ratio"):
                    number(row, f"{scope}_{field}", context)
                power = number(row, f"{scope}_energy_j", context)
                require(power > 0, context, f"{scope} energy must be positive")
                if power > 0:
                    same(number(row, f"{scope}_tops_per_w", context),
                         number(row, f"{scope}_ops", context) / power / 1e12, context, f"{scope} TOPS/W")
                if baseline.get(f"{scope}_tops_per_w"):
                    reference_power = number(baseline, f"{scope}_tops_per_w", context)
                    if reference_power > 0:
                        same(number(row, f"{scope}_ee_ratio", context),
                             number(row, f"{scope}_tops_per_w", context) / reference_power,
                             context, f"{scope} TOPS/W ratio")
                if scope != "request":
                    number(row, f"{scope}_admission_fraction", context, 0, 1)

    task_sha = hashlib.sha256(hellaswag.read_bytes()).hexdigest()
    name = "03_hellaswag"
    rows = read_table(root, name, ("model", "variant"), itertools.product(MODELS, TASK_VARIANTS), errors)
    for key, row in rows.items():
        context = (name, *key)
        require(number(row, "items", context) == TASK_ITEMS, context, "incorrect validation sample count")
        require(row.get("dataset_sha256") == task_sha, context, "validation dataset hash mismatch")
        flag(row, "attention_hardware_errors", False, context)
        for field in ("accuracy", "acc_norm"):
            number(row, field, context, 0, 1)

    def phased_keys(options):
        return ((*request, phase, option) for request, phase, option
                in itertools.product(REQUESTS, PHASES, options))

    for name, options in (("04_energy_efficiency", SYSTEMS), ("05_incremental", INCREMENTS)):
        rows = read_table(root, name, (*BASE, "phase", "variant"), phased_keys(options), errors)
        for key, row in rows.items():
            context = (name, *key)
            for field in ("energy_j", "latency_s", "tops_per_w", "ops", "external_transfer_bits", "data_movement_j"):
                number(row, field, context)
            flag(row, "external_memory_energy_modeled", False, context)
            require(bool(row.get("provenance_or_missing")), context, "missing energy provenance")
            energy = number(row, "energy_j", context)
            require(energy > 0, context, "phase energy must be positive")
            if energy > 0:
                same(number(row, "tops_per_w", context), number(row, "ops", context) / energy / 1e12,
                     context, "incorrect TOPS/W")
            if name == "05_incremental":
                reference = rows.get((*key[:-1], "a-mx"), {})
                ref_power = number(reference, "tops_per_w", context)
                value = number(row, "normalized_tops_per_w", context)
                if ref_power > 0:
                    same(value, number(row, "tops_per_w", context) / ref_power, context, "incorrect a-MX normalization")

    name = "06_energy_breakdown"
    rows = read_table(root, name, (*BASE, "phase", "component"), phased_keys(COMPONENTS), errors)
    totals = Counter()
    for key, row in rows.items():
        context = (name, *key)
        require(row.get("variant") == "absmx", context, "missing absMX admission trace")
        flag(row, "external_memory_energy_modeled", False, context)
        number(row, "energy_j", context)
        totals[key[:-1]] += number(row, "energy_share_percent", context, 0, 100)
    for key, total in totals.items():
        same(total, 100., (name, *key), "component percent sum")

    dataset_hashes = {"wikitext2": hashlib.sha256(wikitext.read_bytes()).hexdigest(),
                      "lambada": hashlib.sha256(lambada.read_bytes()).hexdigest()}
    name = "07_table_ii"
    rows = read_table(root, name, ("model", "dataset", "variant"),
                      itertools.product(MODELS, DATASETS, VARIANTS), errors)
    wide = read_table(root, "07_table_ii_wide", ("model",), ((model,) for model in MODELS), errors)
    for key, row in rows.items():
        model, dataset, variant = key
        context = (name, *key)
        ppl = number(row, "ppl", context, 1)
        nll = number(row, "mean_nll", context)
        if ppl >= 1:
            same(math.log(ppl), nll, context, "PPL disagrees with mean NLL")
        require(number(row, "samples", context) == 8, context, "expected eight samples")
        require(number(row, "context_length", context) == 1024, context, "incorrect context limit")
        number(row, "max_effective_context", context, 2, 1024)
        number(row, "prediction_tokens", context, 8, 8 * 1023)
        require(row.get("dataset_sha256") == dataset_hashes.get(dataset), context, "dataset mismatch")
        flag(row, "attention_hardware_errors", False, context)
        baseline = rows.get((model, dataset, "bf16"), {})
        base_ppl = number(baseline, "ppl", context, 1)
        delta = number(row, "delta_pct_vs_bf16", context, -100)
        if base_ppl >= 1:
            same(delta, 100 * (ppl / base_ppl - 1), context, "incorrect BF16 delta")
        for field in ("tokens_sha256", "prediction_tokens", "seed", "max_effective_context"):
            require(bool(row.get(field)) and row.get(field) == baseline.get(field), context, f"{field} differs from BF16")
        wide_row = wide.get((model,), {})
        flag(wide_row, "attention_hardware_errors", False, context)
        require(number(wide_row, "context_length", context) == 1024, context, "incorrect wide-table context")
        same(number(wide_row, f"{variant}_{dataset}_ppl", context, 1), ppl, context, "wide-table PPL differs")
        if variant == "all_errors":
            same(number(wide_row, f"{dataset}_all_errors_delta_pct_vs_bf16", context, -100),
                 delta, context, "wide-table combined delta differs")

    try:
        status = json.loads((root / "revision_status.json").read_text(encoding="utf-8"))
        missing = status.get("missing_rows", {})
        require(bool(missing) and all(type(value) is int and value == 0 for value in missing.values()),
                "revision_status.json", f"missing_rows={missing}")
        for field in ("missing_stream_profiles", "missing_incremental_profiles"):
            require(status.get(field) == [], "revision_status.json", f"{field}={status.get(field)}")
        require(status.get("external_memory_energy_modeled") is False
                and status.get("external_memory_pj_per_bit") == 0,
                "revision_status.json", "expected on-chip efficiency with zero external-memory energy")
        require(bool(status.get("external_memory_energy_provenance")), "revision_status.json",
                "missing external-memory boundary provenance")
        require(status.get("scope") == "model_matmuls" and status.get("attention_hardware_errors") is False,
                "revision_status.json", "incorrect numeric or energy scope")
    except (OSError, ValueError) as error:
        errors.append(str(error))
    return {"passed": not errors, "expected_row_counts": COUNTS, "errors": errors}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--hellaswag", required=True, type=Path)
    parser.add_argument("--wikitext", required=True, type=Path)
    parser.add_argument("--lambada", required=True, type=Path)
    args = parser.parse_args()
    report = validate(args.results, args.hellaswag, args.wikitext, args.lambada)
    path = args.results / "validation.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{path}: {'passed' if report['passed'] else str(len(report['errors'])) + ' validation errors'}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
