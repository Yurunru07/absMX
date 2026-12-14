#!/usr/bin/env bash
set -euo pipefail
output=results/epsilon_energy

verify() {
    python3 - "$output" <<'PY'
import csv
import json
import math
import sys
from itertools import product
from pathlib import Path

root = Path(sys.argv[1])
models = ('opt-125m', 'opt-350m', 'opt-1.3b', 'qwen3-4b', 'qwen3-8b')
lengths = ((1024, 128), (1024, 512), (128, 512), (128, 1024))
epsilons = (0.0, *(2.0 ** -power for power in range(8, 3, -1)))
def key(row, raw=False):
    prompt, output = ('prompt', 'output') if raw else ('prompt_tokens', 'output_tokens')
    return (row['model'], int(row[prompt]), int(row[output]), float(row['epsilon']))

def parse_table(relative_path, selected_models):
    with (root / relative_path).open(encoding='utf-8-sig', newline='') as source:
        rows = list(csv.DictReader(source))
    expected = {(model, *length, epsilon)
                for model, length, epsilon in product(selected_models, lengths, epsilons)}
    if len(rows) != len(expected) or {key(row) for row in rows} != expected:
        raise ValueError(f'Incorrect key coverage in {relative_path}')
    return rows

energy = parse_table('01_efda_energy.csv', models)
ppl = parse_table('ppl/01_efda_ppl_by_length.csv', models[:3])
raw = [json.loads(line) for line in (root / 'admission_counts.jsonl').read_text().splitlines()]
traces = {key(row, raw=True): row for row in raw}
if len(raw) != len(energy) or traces.keys() != {key(row) for row in energy}:
    raise ValueError('Admission trace does not match energy table keys')
for row in energy:
    for phase in ('request', 'prefill', 'decode'):
        fields = ('energy_j', 'latency_s', 'tops_per_w', 'skip_fraction', 'energy_saved_percent')
        if not all(math.isfinite(float(row[f'{phase}_{field}'])) for field in fields):
            raise ValueError(f'Invalid {phase} numeric result for {key(row)}')
    if int(row['samples']) != 4:
        raise ValueError(f'Unexpected energy sample count for {key(row)}')
for row in ppl:
    k = key(row)
    if (int(row['samples']) != 4 or int(row['prediction_tokens']) != 4 * k[2]
            or not math.isfinite(float(row['ppl'])) or float(row['ppl']) <= 0
            or json.loads(row['offsets']) != traces[k]['offsets']):
        raise ValueError(f'Invalid PPL or unpaired samples for {k}')
result = {'status': 'passed', 'energy_rows': len(energy), 'ppl_rows': len(ppl)}
temp = root / 'sweep_status.json.part'
temp.write_text(json.dumps(result, indent=2) + '\n')
temp.replace(root / 'sweep_status.json')
print(json.dumps(result))
PY
}

while tmux has-session -t '=absmx-epsilon-followup' 2>/dev/null; do
    sleep 30
done
if verify; then
    exit 0
fi
for attempt in 1 2; do
    printf '[%s] Resume attempt %s\n' "$(date -Is)" "$attempt"
    if bash "$output/run_remaining.sh" && verify; then
        exit 0
    fi
done
printf '[%s] Sweep requires inspection. See run.log and followup.log.\n' "$(date -Is)" >&2
exit 1
