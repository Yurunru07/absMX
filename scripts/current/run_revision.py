"""Run or collect the IEEE IoT-J revision experiments and Table II."""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "simulator"))

from absmx_simulator.config import load_config
from absmx_simulator.datapaths import apply_preset
from absmx_simulator.downstream import run_downstream
from absmx_simulator.error_ablation import ablation_rows, run_error_ablation
from absmx_simulator.hardware import run_analytic
from absmx_simulator.reporting import write_records_csv
from absmx_simulator.sensitivity import (
    DEFAULT_EPSILONS, DEFAULT_LENGTHS, _analytic_for_point, _write_checkpoint,
    admission_overrides, run_sensitivity, set_request_length,
)

MODELS = ("opt-125m", "opt-350m", "opt-1.3b", "qwen3-4b", "qwen3-8b")
STREAMS = (3, 7, 15, 31)
EPS = 2 ** -6
HARDWARE = ("absmx", "a-mx", "b-mx", "cambricon-cim")


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sweep_cases(directory, model, config):
    protocol = directory / "protocol.json"
    if not protocol.is_file():
        return {}
    meta = load_json(protocol)
    if meta["model"] != model or meta.get("accuracy_scope") != "all model matmuls":
        raise ValueError(f"Incompatible sweep protocol: {protocol}")
    mapping = {
        "mx_block_size": config["hardware"]["mx_block_size"],
        "group_size_blocks": config["policy"]["group_size_blocks"],
        "attention_query_tile": config["workload"]["attention_query_tile"],
        "attention_hardware_errors": config["fixed_adc_model"]["attention_hardware_errors"],
    }
    legacy_defaults = {"attention_query_tile": 64, "attention_hardware_errors": True}
    for key, value in mapping.items():
        recorded = meta.get(key, legacy_defaults.get(key))
        if recorded != value:
            raise ValueError(f"Cannot reuse {protocol}: {key} was {recorded}, requested {value}")
    result = {}
    for path in directory.glob("*_combined_eps*_sc*.json"):
        case = load_json(path)
        if any(case.get(key) != val for key, val in meta.items()):
            raise ValueError(f"Result does not match protocol: {path}")
        key = (case["prompt_tokens"], case["output_tokens"], case["epsilon"], case["sc_stream_length"])
        continuation = case["scheduled_mxint8"]["continuation"]
        if (case.get("experiment") != "combined" or key in result or
                list(key[:2]) not in meta["length_pairs"] or
                continuation["prediction_tokens"] != key[1] * meta["samples"] or
                not math.isfinite(continuation["perplexity"])):
            raise ValueError(f"Invalid combined sweep record: {path}")
        result[key] = case
    return result


def case_row(case, config, model, length, epsilon, stream):
    row = {
        "model": model, "prompt_tokens": length[0], "output_tokens": length[1],
        "epsilon": epsilon, "efda_enabled": epsilon > 0, "stream_length": stream, "ppl": None,
        "attention_hardware_errors": config["fixed_adc_model"]["attention_hardware_errors"],
        "ppl_delta_percent": None, "prediction_tokens": None, "seed": None, "samples": None,
    }
    energy_fields = ("tops_per_w", "energy_j", "latency_s", "data_movement_j", "ops",
                     "external_transfer_bits", "chip_sram_bits", "tile_reg_bits")
    for scope in ("request", "prefill", "decode"):
        row.update({f"{scope}_{field}": None for field in energy_fields})
    row.update(prefill_admission_fraction=None, decode_admission_fraction=None,
               adc_conversion_clocks=None, energy_provenance=None)
    row["energy_status"] = "missing_numeric_run"
    row["external_memory_energy_modeled"] = config["energy"]["hbm_pj_per_bit"] > 0
    if not case:
        return row
    quality = case["scheduled_mxint8"]["continuation"]
    summary = _analytic_for_point(
        config, case["scheduler"], *length, stream, efda_enabled=epsilon > 0,
    )
    row.update(
        ppl=quality["perplexity"], prediction_tokens=quality["prediction_tokens"], seed=case["seed"],
        samples=case["samples"],
        energy_status="analytic_estimate" if summary["sc_energy_source"] else "missing_sc_calibration",
        energy_provenance=summary["sc_energy_source"],
        adc_conversion_clocks=summary["adc_conversion_clocks"],
        request_tops_per_w=summary.get("effective_tops_per_w"),
        request_energy_j=summary.get("total_energy_j"),
        request_latency_s=summary["estimated_latency_s"],
    )
    phases = summary["phase_summaries"]
    for phase in phases:
        prefix = phase["phase"]
        row[f"{prefix}_tops_per_w"] = phase.get("effective_tops_per_w")
        row[f"{prefix}_energy_j"] = phase.get("total_energy_j")
        row[f"{prefix}_latency_s"] = phase["latency_s"]
        row[f"{prefix}_ops"] = phase["useful_ops"]
        for field in ("external_transfer_bits", "chip_sram_bits", "tile_reg_bits"):
            row[f"{prefix}_{field}"] = phase[field]
        row[f"{prefix}_admission_fraction"] = 1.0 - case["scheduler"][prefix]["skip_fraction"]
        if "chip_sram_energy_fj" in phase:
            row[f"{prefix}_data_movement_j"] = sum(
                phase[key] for key in ("chip_sram_energy_fj", "tile_reg_energy_fj", "hbm_energy_fj")
            ) * 1e-15
    for field in ("ops", "external_transfer_bits", "chip_sram_bits", "tile_reg_bits", "data_movement_j"):
        counts = [row[f"{phase['phase']}_{field}"] for phase in phases]
        if all(value is not None for value in counts):
            row[f"request_{field}"] = sum(counts)
    return row


def energy_case(config, length, variant, schedule):
    case = copy.deepcopy(config)
    set_request_length(case, *length)
    profile = case["incremental_energy"].get(variant)
    if variant in {"efac", "hybrid"} and (not profile or not schedule):
        return None, "missing_stage_calibration" if not profile else "missing_admission_trace"
    if variant == "absmx" and not schedule:
        return None, "missing_admission_trace"
    if variant in {"efac", "hybrid"}:
        case["energy"].update({key: value for key, value in profile.items()
                               if key not in {"provenance", "macro_clocks_per_digit"}})
        case["datapath"]["macro_clocks_per_digit"] = profile["macro_clocks_per_digit"]
        source = profile["provenance"]
    elif variant not in {"absmx", "absmx_all_admitted"}:
        for field in case["datapath"]:
            if field in {"macro_energy_fj", "macro_clocks_per_digit", "enable_admission",
                         "adc_skip_saving_fj_per_block", "charge_controller"}:
                case["datapath"][field] = None
        apply_preset(case, variant)
        source = case["datapath"]["provenance"]
        if variant == "a-mx" and (efac_profile := case["incremental_energy"].get("efac")):
            case["energy"]["hybrid_adder_fj_per_tile_invocation"] = efac_profile[
                "hybrid_adder_fj_per_tile_invocation"
            ]
            source += "; binary tile accumulator retained by +EFAC: " + efac_profile["provenance"]
    else:
        source = case["datapath"]["provenance"]
    use_trace = variant in {"absmx", "efac", "hybrid"}
    case["policy"].update(trace_csv=None, overrides=admission_overrides(schedule) if use_trace else {})
    return run_analytic(case)["summary"], source


def energy_outputs(config, model, length, schedule, system, incremental, breakdown):
    variants = (*HARDWARE, "absmx_all_admitted", "efac", "hybrid")
    results = {variant: energy_case(config, length, variant, schedule) for variant in variants}
    common = {"model": model, "prompt_tokens": length[0], "output_tokens": length[1]}
    for phase in ("prefill", "decode"):
        phases = {
            variant: next((p for p in summary["phase_summaries"] if p["phase"] == phase), None)
            if summary else None
            for variant, (summary, _) in results.items()
        }
        ref = phases["a-mx"]
        for variant in variants:
            if variant == "absmx_all_admitted":
                continue
            entry = phases[variant] or {}
            row = {
                **common, "phase": phase, "variant": variant, "tops_per_w": entry.get("effective_tops_per_w"),
                "energy_j": entry.get("total_energy_j"), "latency_s": entry.get("latency_s"),
                "ops": entry.get("useful_ops"), "external_transfer_bits": entry.get("external_transfer_bits"),
                "external_memory_energy_modeled": config["energy"]["hbm_pj_per_bit"] > 0,
                "data_movement_j": (
                    sum(entry[field] for field in ("chip_sram_energy_fj", "tile_reg_energy_fj", "hbm_energy_fj"))
                    * 1e-15 if entry else None
                ),
                "provenance_or_missing": results[variant][1],
            }
            if variant in HARDWARE:
                system.append(row)
            if variant in ("a-mx", "efac", "hybrid", "absmx"):
                incremental.append({
                    **row, "normalized_tops_per_w": (
                        entry["effective_tops_per_w"] / ref["effective_tops_per_w"] if entry and ref else None
                    ),
                })
        variant = "absmx" if phases["absmx"] else "absmx_all_admitted"
        entry = phases[variant]
        if not entry:
            continue
        components = {
            "CIM macro": entry["macro_energy_fj"],
            "EFAC": entry["mx_controller_energy_fj"],
            "HSAA": entry["hybrid_adder_energy_fj"],
            "Bias & accumulation": entry["numeric_weight_update_energy_fj"] + entry["numeric_input_update_energy_fj"],
            "Data movement": entry["chip_sram_energy_fj"] + entry["tile_reg_energy_fj"] + entry["hbm_energy_fj"],
            "Leakage": entry["leakage_energy_fj"],
        }
        total = sum(components.values()) * 1e-15
        if not math.isclose(total, entry["total_energy_j"], rel_tol=1e-10):
            raise RuntimeError(f"Energy breakdown does not reconcile: {common}, {phase}")
        for component, value in components.items():
            breakdown.append({
                **common, "phase": phase, "variant": variant, "component": component,
                "energy_j": value * 1e-15, "energy_share_percent": 100 * value * 1e-15 / total,
                "external_memory_energy_modeled": config["energy"]["hbm_pj_per_bit"] > 0,
            })


def collect(config, args):
    root = args.output_dir
    eps_rows, stream_rows, task_rows, system, incremental, breakdown = [], [], [], [], [], []
    for model in args.models:
        config["workload"]["model"] = model
        cases = sweep_cases(root / model / "sensitivity", model, config)
        for length in args.lengths:
            def get(epsilon, stream):
                return cases.get((*length, epsilon, stream))

            epsilon_data = [case_row(get(epsilon, 7), config, model, length, epsilon, 7)
                            for epsilon in DEFAULT_EPSILONS]
            stream_data = [case_row(get(EPS, stream), config, model, length, EPS, stream)
                           for stream in STREAMS]
            for rows, baseline in ((epsilon_data, epsilon_data[0]), (stream_data, stream_data[1])):
                for row in rows:
                    if row["ppl"] is not None and baseline["ppl"] is not None:
                        row["ppl_delta_percent"] = 100 * (row["ppl"] / baseline["ppl"] - 1)
                    for scope in ("request", "prefill", "decode"):
                        key = f"{scope}_tops_per_w"
                        row[f"{scope}_ee_ratio"] = row[key] / baseline[key] if row[key] and baseline[key] else None
            eps_rows.extend(epsilon_data)
            stream_rows.extend(stream_data)
            anchor = get(EPS, 7)
            energy_outputs(config, model, length, anchor["scheduler"] if anchor else {},
                           system, incremental, breakdown)

        path = root / model / "hellaswag.json"
        task = load_json(path) if path.is_file() else {}
        if task and (task.get("backend") != "all_model_matmuls_downstream" or
                     task.get("model") != model or task.get("epsilon") != EPS or
                     task.get("sc_stream_length") != 7 or
                     task.get("attention_hardware_errors", True) !=
                     config["fixed_adc_model"]["attention_hardware_errors"]):
            raise ValueError(f"Incompatible HellaSwag result: {path}")
        for key, variant in (("baseline", "ideal_mxint8"), ("scheduled_mxint8", "absmx")):
            entry = task.get(key, {}).get("hellaswag", {})
            task_rows.append({
                "model": model, "variant": variant, "items": entry.get("items"),
                "attention_hardware_errors": variant == "absmx" and config["fixed_adc_model"]["attention_hardware_errors"],
                "accuracy": entry.get("accuracy"), "acc_norm": entry.get("accuracy_length_normalized"),
                "seed": task.get("seed"), "dataset_sha256": task.get("dataset_sha256"),
            })
    tables = {
        "01_efda": eps_rows, "02_stream": stream_rows, "03_hellaswag": task_rows,
        "04_energy_efficiency": system, "05_incremental": incremental, "06_energy_breakdown": breakdown,
    }
    for name, rows in tables.items():
        print(write_records_csv(root / f"{name}.csv", rows))
    table_ii, table_ii_wide = write_table_ii(root, args.models, config)
    status = {
        "scope": "model_matmuls",
        "attention_hardware_errors": config["fixed_adc_model"]["attention_hardware_errors"],
        "external_memory_energy_modeled": config["energy"]["hbm_pj_per_bit"] > 0,
        "external_memory_pj_per_bit": config["energy"]["hbm_pj_per_bit"],
        "external_memory_energy_provenance": config["energy"]["provenance"]["hbm_pj_per_bit"],
        "missing_stream_profiles": [length for length in (3, 15, 31)
                                    if length not in config["sc_energy_by_stream_length"]],
        "missing_incremental_profiles": [name for name in ("efac", "hybrid")
                                         if name not in config["incremental_energy"]],
        "missing_rows": {
            "01_efda_ppl": sum(row["ppl"] is None for row in eps_rows),
            "01_efda_energy_efficiency": sum(row["request_tops_per_w"] is None for row in eps_rows),
            "02_stream_ppl": sum(row["ppl"] is None for row in stream_rows),
            "02_stream_energy_efficiency": sum(row["request_tops_per_w"] is None for row in stream_rows),
            "03_hellaswag": sum(row["accuracy"] is None for row in task_rows),
            "04_energy_efficiency": sum(row["tops_per_w"] is None for row in system),
            "05_incremental": sum(row["tops_per_w"] is None for row in incremental),
            "06_breakdown_reference_only": sum(row["variant"] != "absmx" for row in breakdown),
            "07_table_ii_ppl": sum(row["ppl"] is None for row in table_ii),
        },
    }
    _write_checkpoint(root / "revision_status.json", status)
    return {**tables, "07_table_ii": table_ii, "07_table_ii_wide": table_ii_wide}


def write_table_ii(root, models, config):
    rows, wide = ablation_rows(root, models, config["fixed_adc_model"]["attention_hardware_errors"])
    print(write_records_csv(root / "07_table_ii.csv", rows))
    print(write_records_csv(root / "07_table_ii_wide.csv", wide))
    return rows, wide


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("preflight", "sensitivity", "hellaswag", "table-ii", "collect"))
    parser.add_argument("--config", type=Path, default=ROOT / "configs/review_candidates/revision_llm.yaml")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--model-root", type=Path)
    parser.add_argument("--model-path", action="append", default=[], metavar="NAME=PATH")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--text-file", type=Path)
    parser.add_argument("--hellaswag", type=Path)
    parser.add_argument("--wikitext", type=Path, default=ROOT / "traces/wikitext2_uniform_8x1024_texts.json",
                        help="Table II WikiText-2 text windows (default: bundled eight samples)")
    parser.add_argument("--lambada", type=Path, help="Table II LAMBADA full texts in TXT, JSON or JSONL")
    parser.add_argument("--max-items", type=int, default=0)
    parser.add_argument("--max-samples", type=int, help="Samples per dataset or length (Table II: 8, sweep: 4)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--vector-chunk", type=int, default=8)
    parser.add_argument("--with-isolations", action="store_true",
                        help="Also run EFDA-only, SC-only and analog-only quality diagnostics")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--lengths", nargs="+", default=[f"{p}/{o}" for p, o in DEFAULT_LENGTHS])
    args = parser.parse_args()
    if args.max_samples is None:
        args.max_samples = 8 if args.action == "table-ii" else 4
    try:
        args.lengths = tuple(dict.fromkeys(tuple(map(int, value.split("/"))) for value in args.lengths))
    except ValueError:
        parser.error("use positive prompt/output lengths")
    if any(len(pair) != 2 or min(pair) <= 0 for pair in args.lengths):
        parser.error("use positive prompt/output lengths")
    if args.max_samples < 1 or args.vector_chunk < 1 or args.max_items < 0:
        parser.error("sample count and vector chunk must be positive; max-items can be zero for all")
    config = load_config(args.config)
    if config["workload"]["scope"] != "model_matmuls" or config["workload"]["mode"] != "both":
        parser.error("the revision requires workload.scope=model_matmuls and workload.mode=both")
    if config["datapath"]["preset"] != "absmx" or not config["datapath"]["enable_admission"]:
        parser.error("the revision requires the absMX datapath with admission enabled")
    if config["host_attention"]["enabled"]:
        parser.error("the revision requires host_attention.enabled=false")
    if args.action == "collect":
        if min(output for _, output in args.lengths) < 2:
            parser.error("the prefill/decode comparison requires at least 2 output tokens")
        collect(config, args)
        return
    overrides = {}
    for value in args.model_path:
        model, sep, path = value.partition("=")
        if not sep or model not in args.models or not path:
            parser.error("--model-path requires a selected NAME=PATH")
        overrides[model] = Path(path)
    if args.model_root is None and any(model not in overrides for model in args.models):
        parser.error("provide --model-root or --model-path for each selected model")
    if args.action in {"sensitivity", "preflight"} and args.text_file is None:
        parser.error("--text-file is required for sweep execution")
    if args.action == "hellaswag" and args.hellaswag is None:
        parser.error("--hellaswag is required")
    if args.action == "table-ii":
        if args.lambada is None:
            parser.error("--lambada is required for Table II")
        if args.dtype != "bfloat16":
            parser.error("Table II uses --dtype bfloat16")
        for source in (args.wikitext, args.lambada):
            if not source.is_file():
                parser.error(f"Table II input does not exist: {source}")
    for model in args.models:
        folder = args.output_dir / model
        folder.mkdir(parents=True, exist_ok=True)
        config["workload"]["model"] = model
        model_path = overrides[model] if model in overrides else args.model_root / model
        config["accuracy"].update(
            model_dir=str(model_path.resolve()), device=args.device, dtype=args.dtype,
            vector_chunk=args.vector_chunk, seed=args.seed, max_samples=args.max_samples,
        )
        if args.action in {"preflight", "sensitivity"}:
            config["accuracy"]["text_file"] = str(args.text_file.resolve())
            out = folder / "sensitivity"
            out.mkdir(exist_ok=True)
            run_sensitivity(config, argparse.Namespace(
                epsilons=DEFAULT_EPSILONS, streams=STREAMS, lengths=args.lengths,
                preflight=args.action == "preflight", resume=True, primary_only=not args.with_isolations,
            ), out)
        elif args.action == "table-ii":
            run_error_ablation(config, {"wikitext2": args.wikitext.resolve(), "lambada": args.lambada.resolve()},
                               folder / "table_ii")
            write_table_ii(args.output_dir, args.models, config)
        else:
            from hashlib import sha256
            data = args.hellaswag.resolve()
            config["policy"]["error_budget"] = EPS
            config["fixed_adc_model"]["sc_stream_length"] = 7
            config["downstream"].update(tasks={"hellaswag": str(data)}, max_items=args.max_items,
                                        max_length=1024)
            result = run_downstream(config, checkpoint_dir=folder / "hellaswag_checkpoints")
            result["dataset_sha256"] = sha256(data.read_bytes()).hexdigest()
            _write_checkpoint(folder / "hellaswag.json", result)


if __name__ == "__main__":
    main()
