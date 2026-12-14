#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname -- "$0")/../.."

readonly prep=results/revision_preparation
readonly config=configs/review_candidates/revision_formal.yaml
readonly revision_python=/data/miniconda/envs/torch/bin/python
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
exec >> "$prep/formal_queue.log" 2>&1
trap 'status=$?; printf "[%s] Queue exited with status %s\n" "$(date -Is)" "$status"' EXIT
printf '[%s] Waiting for GPU timing diagnostics\n' "$(date -Is)"
while tmux has-session -t '=absmx-timing' 2>/dev/null; do
    sleep 15
done

PYTHONPATH=simulator "$revision_python" -B - <<'PY'
import hashlib
import json
import math
from pathlib import Path

from absmx_simulator.config import load_config
from absmx_simulator.sensitivity import _analytic_for_point, _write_checkpoint

root = Path('results/revision_preparation')
pilot_config = root / 'calibration_review.yaml'
formal_config = Path('configs/review_candidates/revision_formal.yaml')
pilot = load_config(pilot_config)
formal = load_config(formal_config)
only_analytic = {'meta', 'sc_energy_by_stream_length', 'incremental_energy', 'energy', '_config_path', '_config_dir'}
# The pilot used an explicit corpus argument, so the default text path only records
# the YAML-relative setting and does not enter the measured token sequence.
for loaded in (pilot, formal):
    loaded['accuracy']['text_file'] = 'traces/wikitext2_test.txt'
for key in formal.keys() - only_analytic:
    if pilot[key] != formal[key]:
        raise ValueError(f'Pilot and formal numeric settings differ at {key}')
sha = hashlib.sha256(pilot_config.read_bytes()).hexdigest()
validated = root / 'timing_formal_config'
validated.mkdir(exist_ok=True)
for model, prompt in [('opt-125m', 128), ('opt-350m', 128), ('qwen3-8b', 1024)]:
    filename = f'{model}_{prompt}_512.json'
    raw_path = root / 'timing_optimized' / filename
    record = json.loads(raw_path.read_text())
    quality = record['quality']['continuation']
    if (record['protocol']['config_sha256'] != sha or quality['prediction_tokens'] != 512
            or not math.isfinite(quality['perplexity']) or set(record['scheduler']) != {'prefill', 'decode'}
            or not all(phase['budget_respected'] for phase in record['scheduler'].values())):
        raise ValueError(f'Pilot did not pass: {raw_path}')
    formal['workload']['model'] = model
    verified = _analytic_for_point(formal, record['scheduler'], prompt, 512, record['sc_stream_length'])
    if not math.isfinite(verified['effective_tops_per_w']):
        raise ValueError(f'Invalid analytic result for {model}')
    _write_checkpoint(validated / filename, {
        **record,
        'timing_source': str(raw_path),
        'formal_config_sha256': hashlib.sha256(formal_config.read_bytes()).hexdigest(),
        'analytic': verified,
    })
    print(f"{model}: {record['quality']['elapsed_s']:.1f} s, "
          f"peak {record['peak_reserved_bytes']/2**30:.2f} GiB reserved, 512 scoring tokens")
PY

printf '[%s] Launching formal revision\n' "$(date -Is)"
bash "$prep/run_formal.sh" "$config"
