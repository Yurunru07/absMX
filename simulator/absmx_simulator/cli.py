"""Command-line interface for analytic, tensor, model, and combined evaluation."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any, Dict, List

import yaml

from .accuracy import ffn_kind, run_accuracy
from .config import load_config, set_dotted, validate_config
from .datapaths import apply_preset as apply_datapath_preset
from .downstream import run_downstream
from .hardware import run_analytic
from .numeric import run_tensor_experiment
from .reporting import (
    print_accuracy,
    print_analytic,
    write_json,
    write_records_csv,
    write_workload_csv,
)


def _output_dir(args: argparse.Namespace, config: Dict[str, Any]) -> Path:
    if args.output_dir:
        path = Path(args.output_dir)
    else:
        path = Path("absmx_sim_results") / str(config["meta"]["name"])
    path.mkdir(parents=True, exist_ok=True)
    return path.resolve()


def _apply_datapath_override(args: argparse.Namespace, config: Dict[str, Any]) -> None:
    """Re-resolve the datapath preset and workload model from CLI flags."""

    model = getattr(args, "model", None)
    if model:
        config["workload"]["model"] = str(model).strip().lower()
    preset = getattr(args, "datapath", None)
    if preset:
        # Clear stale per-field overrides so the new preset governs.
        for field in (
            "macro_energy_fj",
            "macro_clocks_per_digit",
            "enable_admission",
            "adc_skip_saving_fj_per_block",
            "charge_controller",
        ):
            config.setdefault("datapath", {})[field] = None
        apply_datapath_preset(config, str(preset))
        validate_config(config)


def _apply_accuracy_overrides(args: argparse.Namespace, config: Dict[str, Any]) -> None:
    for arg_name, config_name in (
        ("model_dir", "model_dir"),
        ("text_file", "text_file"),
        ("max_samples", "max_samples"),
        ("max_length", "max_length"),
        ("device", "device"),
        ("seed", "seed"),
        ("dtype", "dtype"),
    ):
        value = getattr(args, arg_name, None)
        if value is not None:
            config["accuracy"][config_name] = value
    if getattr(args, "no_baseline", False):
        config["accuracy"]["run_baseline"] = False


def command_analytic(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    _apply_datapath_override(args, config)
    if args.lengths:
        from .sensitivity import set_request_length

        set_request_length(config, *args.lengths)
    validate_config(config)
    result = run_analytic(config)
    out = _output_dir(args, config)
    json_path = write_json(out / "analytic_summary.json", result)
    csv_path = write_workload_csv(out / "analytic_workloads.csv", result["workloads"])
    summary = result["summary"]
    if summary["scope"] in {"ffn_attention", "model_matmuls"}:
        write_records_csv(out / "cim_matmul_phases.csv", summary["phase_summaries"])
    host = summary.get("host_attention")
    if host and host["phases"]:
        host_rows = []
        for phase, metrics in host["phases"].items():
            attention = metrics["attention"]
            row = {"phase": phase, **{k: v for k, v in metrics.items() if k != "attention"}}
            row.update({f"attention_{k}": v for k, v in attention.items() if k != "macs"})
            row.update({f"attention_{k}_macs": v for k, v in attention.get("macs", {}).items()})
            host_rows.append(row)
        write_records_csv(out / "host_attention_phases.csv", host_rows)
    print_analytic(result)
    print(f"  JSON:                 {json_path}")
    print(f"  CSV:                  {csv_path}")


def command_tensor(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    result = run_tensor_experiment(config, args.m, args.k, args.n)
    out = _output_dir(args, config)
    path = write_json(out / "tensor_accuracy.json", result)
    print("absMX tensor simulation")
    for row in result["records"]:
        print(
            f"  admitted={row['admitted']} p={row['precision_bits']} r={row['digit_bits']} "
            f"cycles={row['digit_cycles']} exact={row['integer_reconstruction_exact']} "
            f"SQNR={row['sqnr_db']:.3f} dB cosine={row['cosine_similarity']:.8f}"
        )
    print(f"  JSON: {path}")


def command_accuracy(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    _apply_accuracy_overrides(args, config)
    result = run_accuracy(config)
    out = _output_dir(args, config)
    path = write_json(out / "model_accuracy.json", result)
    print_accuracy(result)
    print(f"  JSON:                 {path}")


def _token_lengths(text: str) -> tuple[int, int]:
    try:
        prompt, output = map(int, text.split("/"))
        if min(prompt, output) <= 0:
            raise ValueError
    except ValueError:
        raise argparse.ArgumentTypeError("expected positive prompt/output token counts") from None
    return prompt, output


def command_sensitivity(args: argparse.Namespace) -> None:
    from .sensitivity import run_sensitivity

    config = load_config(args.config)
    _apply_datapath_override(args, config)
    _apply_accuracy_overrides(args, config)
    if args.vector_chunk is not None:
        config["accuracy"]["vector_chunk"] = args.vector_chunk
    validate_config(config)
    if any(not 0 <= value < 1 for value in args.epsilons):
        raise ValueError("All budgets must be in [0, 1)")
    if any(value < 1 for value in args.streams):
        raise ValueError("Stochastic stream lengths must be positive")
    run_sensitivity(config, args, _output_dir(args, config))


def command_e2e(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    _apply_accuracy_overrides(args, config)
    accuracy = run_accuracy(config)
    analytic_config = copy.deepcopy(config)
    coupling = {
        "enabled": False,
        "reason": "accuracy backend used the configured single admission state",
    }
    if config["accuracy"]["policy_mode"] == "importance_rules":
        grouped: Dict[str, Dict[tuple[int, int], int]] = {"fc1": {}, "fc2": {}}
        for layer_name, counts in accuracy["scheduler_stats"]["layer_mode_block_counts"].items():
            kind = ffn_kind(layer_name)
            if kind is None:
                continue
            for mode_name, count in counts.items():
                precision_text, digit_text = mode_name.split("_")
                mode = (int(precision_text[1:]), int(digit_text[1:]))
                grouped[kind][mode] = grouped[kind].get(mode, 0) + int(count)
        overrides: Dict[str, List[Dict[str, Any]]] = {}
        for kind, counts in grouped.items():
            total = sum(counts.values())
            if not total:
                continue
            overrides[kind] = [
                {
                    "precision_bits": mode[0],
                    "digit_bits": mode[1],
                    "fraction": count / total,
                }
                for mode, count in sorted(counts.items())
            ]
        if overrides:
            analytic_config["policy"]["trace_csv"] = None
            analytic_config["policy"]["overrides"] = overrides
            coupling = {
                "enabled": True,
                "source": (
                    "per-output-channel input-block decisions observed during "
                    "local-model perplexity evaluation"
                ),
                "analytic_overrides": overrides,
                "limitation": (
                    "The sampled prefill distribution is applied to analytic prefill/decode workloads; "
                    "profile decode separately before using it as a paper result. "
                    "Fractions preserve exact output-specific decisions but the analytic model "
                    "aggregates them by FC1/FC2 mode."
                ),
            }
    analytic = run_analytic(analytic_config)
    tensor = run_tensor_experiment(config, args.m, args.k, args.n)
    combined = {
        "analytic": analytic,
        "tensor": tensor,
        "model_accuracy": accuracy,
        "accuracy_to_hardware_coupling": coupling,
        "interpretation": {
            "area_energy_latency": "analytic calibrated model",
            "local_numeric_error": "tensor MXINT8 kernel",
            "end_to_end_accuracy": "local-model perplexity backend",
            "adc": "fixed 6-bit SC-ADC on the admitted two-cycle 4-bit-digit path",
        },
    }
    out = _output_dir(args, config)
    path = write_json(out / "end_to_end.json", combined)
    write_workload_csv(out / "analytic_workloads.csv", analytic["workloads"])
    print_analytic(analytic)
    print()
    print_accuracy(accuracy)
    print(f"  Combined JSON:        {path}")


def _parse_value(text: str) -> Any:
    return yaml.safe_load(text)


def command_sweep(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    values = [_parse_value(value.strip()) for value in args.values.split(",")]
    records: List[Dict[str, Any]] = []
    out = _output_dir(args, config)
    for index, value in enumerate(values):
        case = copy.deepcopy(config)
        set_dotted(case, args.field, value)
        validate_config(case)
        result = run_analytic(case)
        summary = result["summary"]
        area = result["area"]
        records.append(
            {
                "field": args.field,
                "value": value,
                "chip_area_mm2": area["estimated_chip_mm2"],
                "area_overhead_percent": area["incremental_percent"],
                "energy_j": summary["total_energy_j"],
                "latency_s": summary["estimated_latency_s"],
                "average_power_w": summary["average_power_w"],
                "tops": summary["effective_tops"],
                "tops_per_w": summary["effective_tops_per_w"],
                "chip_traffic_reduction_fraction": summary["chip_traffic_reduction_fraction"],
            }
        )
        write_json(out / f"sweep_case_{index:03d}.json", result)
    path = write_json(out / "sweep_summary.json", {"records": records})
    csv_path = write_records_csv(out / "sweep_summary.csv", records)
    print(f"Sweep: {args.field}")
    for record in records:
        print(
            f"  {record['value']!r}: area={record['chip_area_mm2']:.6f} mm^2, "
            f"energy={record['energy_j']:.6g} J, latency={record['latency_s']:.6g} s, "
            f"eff={record['tops_per_w']:.4f} TOPS/W"
        )
    print(f"  JSON: {path}")
    print(f"  CSV:  {csv_path}")


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", required=True, help="YAML configuration file")
    parser.add_argument("--output-dir", help="Result directory")


def _add_accuracy(parser: argparse.ArgumentParser, *, include_max_length: bool = True) -> None:
    parser.add_argument("--model-dir", help="Local Hugging Face model snapshot")
    parser.add_argument("--text-file", help="Local JSON list or one-text-per-line file")
    parser.add_argument("--max-samples", type=int)
    if include_max_length:
        parser.add_argument("--max-length", type=int)
    parser.add_argument("--device", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument("--no-baseline", action="store_true")


def _add_datapath(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--datapath",
        help="Datapath preset: absmx, a-mx, b-mx, or cambricon-cim",
    )
    parser.add_argument(
        "--model",
        help="Override workload.model (e.g. opt-350m, qwen3-8b)",
    )


def command_downstream(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    _apply_datapath_override(args, config)
    _apply_accuracy_overrides(args, config)
    if getattr(args, "task", None):
        tasks = {}
        for entry in args.task:
            if "=" not in entry:
                raise ValueError(
                    f"--task expects name=path, got {entry!r}"
                )
            name, path = entry.split("=", 1)
            tasks[name.strip()] = path.strip()
        config.setdefault("downstream", {})["tasks"] = tasks
    if getattr(args, "max_items", None) is not None:
        config.setdefault("downstream", {})["max_items"] = args.max_items
    result = run_downstream(config)
    out = _output_dir(args, config)
    path = write_json(out / "downstream_accuracy.json", result)
    print("absMX downstream task accuracy")
    print(f"  Model:                {result['model_dir_name']}")
    print(f"  Device/dtype:         {result['device']} / {result['dtype']}")
    for task in result["tasks"]:
        scheduled = result["scheduled_mxint8"][task]
        line = (
            f"  {task}: acc={scheduled['accuracy']:.4f} "
            f"acc_norm={scheduled['accuracy_length_normalized']:.4f} "
            f"(n={scheduled['items']})"
        )
        if task in result["baseline"]:
            base = result["baseline"][task]
            line += (
                f" | baseline acc={base['accuracy']:.4f} "
                f"acc_norm={base['accuracy_length_normalized']:.4f}"
            )
        print(line)
    print(f"  JSON: {path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fixed-ADC absMX simulator for area, accuracy, energy/power, traffic, and speed"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    analytic = sub.add_parser("analytic", help="Analytic area/energy/latency/traffic evaluation")
    _add_common(analytic)
    _add_datapath(analytic)
    analytic.add_argument("--lengths", type=_token_lengths, help="Prompt/output token counts")
    analytic.set_defaults(func=command_analytic)

    tensor = sub.add_parser("tensor", help="Small tensor-level numeric validation")
    _add_common(tensor)
    tensor.add_argument("--m", type=int, default=8)
    tensor.add_argument("--k", type=int, default=256)
    tensor.add_argument("--n", type=int, default=16)
    tensor.set_defaults(func=command_tensor)

    accuracy = sub.add_parser("accuracy", help="Local-model end-to-end perplexity evaluation")
    _add_common(accuracy)
    _add_accuracy(accuracy)
    _add_datapath(accuracy)
    accuracy.set_defaults(func=command_accuracy)

    from .sensitivity import DEFAULT_EPSILONS

    sensitivity = sub.add_parser("sensitivity", help="Phase-aware EFDA and SC sweeps")
    _add_common(sensitivity)
    _add_accuracy(sensitivity, include_max_length=False)
    _add_datapath(sensitivity)
    sensitivity.add_argument("--lengths", nargs="+", type=_token_lengths)
    sensitivity.add_argument("--epsilons", nargs="+", type=float, default=DEFAULT_EPSILONS)
    sensitivity.add_argument(
        "--streams", nargs="*", type=int, default=(3, 7, 15, 31),
        help="Stochastic stream lengths (default: 3 7 15 31)",
    )
    sensitivity.add_argument("--vector-chunk", type=int)
    sensitivity.add_argument("--preflight", action="store_true", help="Check assets and sweep size without loading weights")
    sensitivity.add_argument("--resume", action="store_true", help="Reuse completed JSON cases after protocol validation")
    sensitivity.add_argument("--seed", type=int)
    sensitivity.add_argument("--dtype", choices=("auto", "float32", "float16", "bfloat16"))
    sensitivity.set_defaults(func=command_sensitivity)

    downstream = sub.add_parser(
        "downstream", help="Zero-shot downstream task accuracy (HellaSwag, Mobile-MMLU)"
    )
    _add_common(downstream)
    _add_accuracy(downstream)
    _add_datapath(downstream)
    downstream.add_argument(
        "--task", action="append",
        help="Task as name=path (repeatable), e.g. hellaswag=/data/hellaswag_val.jsonl",
    )
    downstream.add_argument("--max-items", type=int, help="Limit items per task")
    downstream.set_defaults(func=command_downstream)

    e2e = sub.add_parser("e2e", help="Run analytic, tensor, and local-model accuracy backends")
    _add_common(e2e)
    _add_accuracy(e2e)
    e2e.add_argument("--m", type=int, default=8)
    e2e.add_argument("--k", type=int, default=256)
    e2e.add_argument("--n", type=int, default=16)
    e2e.set_defaults(func=command_e2e)

    sweep = sub.add_parser("sweep", help="Sweep one scalar analytic configuration field")
    _add_common(sweep)
    sweep.add_argument("--field", required=True, help="Dotted configuration field")
    sweep.add_argument("--values", required=True, help="Comma-separated YAML scalar values")
    sweep.set_defaults(func=command_sweep)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
