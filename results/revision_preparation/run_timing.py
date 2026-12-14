"""Measure the selected BF16 revision condition at the three required lengths."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from absmx_simulator.accuracy import _load_texts
from absmx_simulator.config import load_config
from absmx_simulator.sensitivity import (
    PhaseHooks, SweepPoint, _analytic_for_point, _check_geometry, _write_checkpoint,
    phase_perplexity, point_config, prepare_weights, token_windows,
)

CASES = (("opt-125m", 128, 512), ("opt-350m", 128, 512), ("qwen3-8b", 1024, 512))
POINT = SweepPoint("combined", 2 ** -6, 7)


def run_case(config_path, texts, destination, model_root, name, prompt, output, protocol):
    start = time.perf_counter()
    path = model_root / name
    config = load_config(config_path)
    config["workload"]["model"] = name
    config["accuracy"].update(device="cuda", dtype="bfloat16", vector_chunk=8, seed=7, max_samples=1)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    windows, offsets = token_windows(tokenizer, texts, prompt + output, 1)
    torch.cuda.reset_peak_memory_stats()
    model = AutoModelForCausalLM.from_pretrained(
        path, torch_dtype=torch.bfloat16, local_files_only=True, attn_implementation="eager",
    ).to("cuda").eval()
    _check_geometry(model.config, config)
    with torch.inference_mode():
        weights = prepare_weights(model, config["hardware"]["mx_block_size"], True)
        hooks = PhaseHooks(point_config(config, POINT), weights, 7)
        steps = 0
        scored_at = time.perf_counter()

        def progress(*_):
            nonlocal steps
            steps += 1
            if steps in {1, 8, 32, 64, 128, 256, 384, output}:
                torch.cuda.synchronize()
                print(f"{name} {steps}/{output} forwards, {time.perf_counter() - scored_at:.1f} s, "
                      f"{torch.cuda.max_memory_allocated() / 2**30:.2f} GiB peak allocated", flush=True)

        reporter = model.base_model.register_forward_hook(progress)
        try:
            with hooks.installed():
                quality = phase_perplexity(model, windows, prompt, output, hooks)
        finally:
            reporter.remove()
        torch.cuda.synchronize()
        schedule = hooks.summary()
        if (quality["continuation"]["prediction_tokens"] != output or set(schedule) != {"prefill", "decode"}
                or not all(phase["budget_respected"] for phase in schedule.values())):
            raise RuntimeError(f"Timing diagnostic failed for {name} {prompt}/{output}")
        _write_checkpoint(destination, {
            "model": name, "gpu": torch.cuda.get_device_name(), "prompt_tokens": prompt,
            "output_tokens": output, "samples": 1, "dtype": "bfloat16", "epsilon": POINT.epsilon,
            "sc_stream_length": POINT.stream_length, "vector_chunk": 8, "offsets": offsets, "seed": 7,
            "attention_hardware_errors": config["fixed_adc_model"]["attention_hardware_errors"],
            "protocol": protocol,
            "quality": quality, "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            "total_elapsed_s": time.perf_counter() - start, "scheduler": schedule,
            "analytic": _analytic_for_point(config, schedule, prompt, output, POINT.stream_length),
        })
        print(f"Finished {name}: {destination}, score time={quality['elapsed_s']:.1f} s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--text-file", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--model-root", required=True, type=Path)
    parser.add_argument("--models", nargs="+", choices=[case[0] for case in CASES])
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    texts = _load_texts(args.text_file, None)
    source = Path(__file__).resolve().parents[2] / "simulator" / "absmx_simulator"
    protocol = {
        "config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(),
        "text_sha256": hashlib.sha256(args.text_file.read_bytes()).hexdigest(),
        "source_sha256": {file.name: hashlib.sha256(file.read_bytes()).hexdigest()
                          for file in sorted(source.glob("*.py"))},
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "model_root": str(args.model_root.resolve()),
    }
    for name, prompt, output in CASES:
        if args.models and name not in args.models:
            continue
        destination = args.output_dir / f"{name}_{prompt}_{output}.json"
        if destination.exists():
            record = json.loads(destination.read_text())
            if record.get("protocol") != protocol:
                raise ValueError(f"{destination} does not match the current timing protocol")
            print(f"Resumed {destination}", flush=True)
            continue
        print(f"Start {name} {prompt}/{output}, epsilon=2^-6, L=7", flush=True)
        run_case(args.config, texts, destination, args.model_root, name, prompt, output, protocol)
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
