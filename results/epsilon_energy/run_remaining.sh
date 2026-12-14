#!/usr/bin/env bash
set -euo pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONPATH=simulator:scripts/current
py=/data/miniconda/envs/torch/bin/python
output=results/epsilon_energy
while tmux has-session -t '=absmx-epsilon-energy' 2>/dev/null; do
    sleep 30
done
if [ "$(wc -l < "$output/admission_counts.jsonl")" -lt 120 ]; then
    "$py" -Bu results/revision_preparation/benchmark_admission_energy.py \
        --models opt-125m opt-350m opt-1.3b qwen3-4b qwen3-8b \
        --lengths 1024/128 1024/512 128/512 128/1024 --samples 4 \
        --destination "$output/admission_counts.jsonl" --sweep --verify
fi
"$py" -Bu scripts/current/collect_attention_energy.py \
    --counts "$output/admission_counts.jsonl" \
    --config configs/review_candidates/revision_epsilon_energy.yaml \
    --output-dir "$output" --epsilon-sweep
"$py" -Bu scripts/current/run_old_scope_length_sweep.py --output-dir "$output/ppl" --samples 4
