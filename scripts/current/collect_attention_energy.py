"""Convert per-model activation admission counts into the performance tables."""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "simulator"))
sys.path.insert(1, str(ROOT / "scripts" / "current"))

from absmx_simulator.config import load_config
from absmx_simulator.reporting import write_records_csv
from run_revision import energy_outputs
from absmx_simulator.sensitivity import DEFAULT_EPSILONS, _analytic_for_point

LENGTHS = ((1024, 128), (1024, 512), (128, 512), (128, 1024))
MODELS = ("opt-125m", "opt-350m", "opt-1.3b", "qwen3-4b", "qwen3-8b")


def schedule_from_record(record):
    phases = defaultdict(lambda: defaultdict(dict))
    for key, value in record["blocks"].items():
        phase, kind, metric = key.split("/")
        phases[phase][kind][metric] = int(value)
    return {
        phase: {
            "by_kind": {
                kind: {"blocks": values.get("total", 0), "rejected": values.get("rejected", 0)}
                for kind, values in kinds.items()
            },
            "blocks": sum(row.get("total", 0) for row in kinds.values()),
            "rejected": sum(row.get("rejected", 0) for row in kinds.values()),
            "skip_fraction": (
                sum(row.get("rejected", 0) for row in kinds.values()) /
                sum(row.get("total", 0) for row in kinds.values())
                if sum(row.get("total", 0) for row in kinds.values()) else 0.0
            ),
        }
        for phase, kinds in phases.items()
    }


def sweep_rows(config, records):
    rows = []
    for (model, prompt, output), cases in records.items():
        if set(cases) != set(DEFAULT_EPSILONS):
            raise ValueError(f"Incomplete epsilon sweep for {model} {prompt}/{output}")
        config["workload"]["model"] = model
        baseline = cases[0.0]
        previous = {}
        for epsilon in DEFAULT_EPSILONS:
            record = cases[epsilon]
            if (record["samples"] != 4 or record["samples"] != baseline["samples"]
                    or record["offsets"] != baseline["offsets"]):
                raise ValueError(f"Unpaired inputs for {model} {prompt}/{output}")
            blocks = record["blocks"]
            if set(blocks) != set(baseline["blocks"]):
                raise ValueError("Operator coverage changed during the epsilon sweep")
            for key, value in blocks.items():
                if key.endswith("/total") and value != baseline["blocks"][key]:
                    raise ValueError(f"Block total changed for {key}")
                if key.endswith("/rejected"):
                    total = blocks[key.removesuffix("/rejected") + "/total"]
                    if not previous.get(key, 0) <= value <= total or (epsilon == 0 and value):
                        raise ValueError(f"Invalid skip count for {key} at {epsilon}")
            previous = blocks
            schedule = schedule_from_record(record)
            summary = _analytic_for_point(config, schedule, prompt, output, 7, efda_enabled=epsilon > 0)
            phases = {p["phase"]: p for p in summary["phase_summaries"]}
            components = {
                "energy_j": lambda p: p["total_energy_j"],
                "data_movement_j": lambda p: sum(p[k] for k in ("chip_sram_energy_fj", "tile_reg_energy_fj", "hbm_energy_fj")) * 1e-15,
                "macro_energy_j": lambda p: p["macro_energy_fj"] * 1e-15,
                "efac_energy_j": lambda p: p["mx_controller_energy_fj"] * 1e-15,
                "latency_s": lambda p: p["latency_s"],
                "ops": lambda p: p["useful_ops"],
                "external_transfer_bits": lambda p: p["external_transfer_bits"],
                "chip_sram_bits": lambda p: p["chip_sram_bits"],
                "tile_reg_bits": lambda p: p["tile_reg_bits"],
            }
            row = {"model": model, "prompt_tokens": prompt, "output_tokens": output,
                   "epsilon": epsilon, "stream_length": 7, "samples": record["samples"],
                   "activation_trace": "shared_bfloat16_teacher_forced",
                   "external_memory_energy_modeled": config["energy"]["hbm_pj_per_bit"] > 0}
            for phase, members in (("prefill", ("prefill",)), ("decode", ("decode",)),
                                   ("request", ("prefill", "decode"))):
                total = sum(schedule[k]["blocks"] for k in members)
                rejected = sum(schedule[k]["rejected"] for k in members)
                row.update({f"{phase}_total_blocks": total, f"{phase}_rejected_blocks": rejected,
                            f"{phase}_skip_fraction": rejected / total})
                for field, value in components.items():
                    row[f"{phase}_{field}"] = sum(value(phases[k]) for k in members)
                energy = row[f"{phase}_energy_j"]
                if not math.isfinite(energy) or energy <= 0:
                    raise ValueError(f"Invalid estimated energy for {model} {prompt}/{output} {phase}")
                row[f"{phase}_tops_per_w"] = row[f"{phase}_ops"] / energy / 1e12
                if epsilon == 0:
                    reference = row
                baseline_energy = reference[f"{phase}_energy_j"]
                row[f"{phase}_epsilon_zero_energy_j"] = baseline_energy
                row[f"{phase}_energy_saved_j"] = baseline_energy - energy
                row[f"{phase}_energy_saved_percent"] = 100 * (1 - energy / baseline_energy)
            rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--counts", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epsilon-sweep", action="store_true")
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    records = {}
    for line in args.counts.read_text(encoding="utf-8").splitlines():
        if line.strip():
            record = json.loads(line)
            key = (record["model"], record["prompt"], record["output"])
            if args.epsilon_sweep:
                cases = records.setdefault(key, {})
                epsilon = record["epsilon"]
                if epsilon in cases:
                    raise ValueError(f"Duplicate epsilon checkpoint for {key}: {epsilon}")
                cases[epsilon] = record
            elif key in records:
                raise ValueError(f"Duplicate admission record for {key}")
            else:
                records[key] = record
    missing = [key for key in ((model, *length) for model in MODELS for length in LENGTHS)
               if key not in records]
    if missing and not (args.epsilon_sweep and args.allow_partial):
        raise RuntimeError(f"Missing attention admission records: {missing}")

    config = load_config(args.config)
    if args.epsilon_sweep:
        rows = sweep_rows(config, records)
        path = write_records_csv(args.output_dir / "01_efda_energy.csv", rows)
        print(f"{path}: {len(rows)} rows, {len(missing)} missing model/length pairs")
        return
    system, incremental, breakdown = [], [], []
    metadata = []
    for model in MODELS:
        config["workload"]["model"] = model
        for prompt, output in LENGTHS:
            record = records[(model, prompt, output)]
            schedule = schedule_from_record(record)
            energy_outputs(config, model, (prompt, output), schedule,
                           system, incremental, breakdown)
            metadata.append({
                "model": model, "prompt_tokens": prompt, "output_tokens": output,
                "samples": record["samples"], "elapsed_s": record["elapsed_s"],
                "peak_gib": record["peak_gib"], "scheduler": schedule,
            })

    args.output_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, rows in (("04_energy_efficiency", system),
                       ("05_incremental", incremental),
                       ("06_energy_breakdown", breakdown)):
        paths[name] = str(write_records_csv(args.output_dir / f"{name}.csv", rows))
    (args.output_dir / "attention_energy_protocol.json").write_text(
        json.dumps({"scope": "model_matmuls", "epsilon": 2 ** -6, "stream_length": 7,
                    "attention_hardware_errors": False, "source_counts": metadata,
                    "outputs": paths}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"rows": {"04_energy_efficiency": len(system),
                                "05_incremental": len(incremental),
                                "06_energy_breakdown": len(breakdown)},
                     "outputs": paths}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
