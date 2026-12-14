#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname -- "$0")/../.."
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONPATH=simulator:scripts/current
mkdir -p results/attention_energy
exec > >(tee -a results/attention_energy/run.log) 2>&1
printf '[%s] Waiting for old-scope precision scan\n' "$(date -Is)"
while tmux has-session -t '=absmx-precision' 2>/dev/null; do sleep 15; done
printf '[%s] Starting five-model attention admission collection\n' "$(date -Is)"
/data/miniconda/envs/torch/bin/python -Bu results/revision_preparation/benchmark_admission_energy.py \
  --models opt-125m opt-350m opt-1.3b qwen3-4b qwen3-8b \
  --lengths 1024/128 1024/512 128/512 128/1024 --samples 4 \
  --destination results/attention_energy/admission_counts.jsonl --verify
printf '[%s] Converting attention admission counts to performance tables\n' "$(date -Is)"
/data/miniconda/envs/torch/bin/python -Bu scripts/current/collect_attention_energy.py \
  --counts results/attention_energy/admission_counts.jsonl \
  --config configs/review_candidates/revision_formal.yaml \
  --output-dir results/revision
printf '[%s] Attention energy pipeline complete\n' "$(date -Is)"
