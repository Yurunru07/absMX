#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname -- "$0")/../.."

if (( $# != 1 )); then
    printf 'Usage: %s FORMAL_YAML\n' "$0" >&2
    exit 2
fi

config="$(realpath -- "$1")"
revision_python=/data/miniconda/envs/torch/bin/python
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
out=results/revision
models=/data/models
text_file=traces/wikitext2_test.txt
wikitext=traces/wikitext2_uniform_8x1024_texts.json
lambada=/data/absmx_inputs/lambada_original_test.jsonl
hellaswag=/data/absmx_inputs/hellaswag_val.jsonl

mkdir -p "$out/logs"
exec 9>"$out/.run.lock"
flock -n 9 || { printf '%s\n' 'A formal revision job is already running.' >&2; exit 1; }
exec > >(tee -a "$out/logs/run.log") 2>&1
printf 'Formal revision starting at %s\n' "$(date -Is)"
sha256sum "$config" "$text_file" "$wikitext" "$lambada" "$hellaswag"

mkdir -p "$out/provenance"
cp -- "$config" "$out/provenance/formal.yaml"
cp -- ../硬件能耗标定核对.md "$out/provenance/"
cp -- results/revision_preparation/{input_sources.md,calibration_verification.json,datasets.log} "$out/provenance/"
{
    "$revision_python" --version
    nvidia-smi --query-gpu=driver_version,name,memory.total,memory.free --format=csv
    "$revision_python" -m pip list --format=freeze
} > "$out/provenance/environment.txt"
sha256sum "$config" "$text_file" "$wikitext" "$lambada" "$hellaswag" \
    scripts/current/{run_revision.py,validate_revision.py} simulator/absmx_simulator/*.py \
    > "$out/provenance/SHA256SUMS.txt"

common=(--config "$config" --model-root "$models" --output-dir "$out")
step() {
    local action="$1"
    shift
    printf '\n[%s] %s\n' "$(date -Is)" "$action"
    "$revision_python" -B scripts/current/run_revision.py "$action" "${common[@]}" "$@" \
        2>&1 | tee -a "$out/logs/$action.log"
}

step preflight --text-file "$text_file"
step table-ii --wikitext "$wikitext" --lambada "$lambada"
step sensitivity --text-file "$text_file"
step hellaswag --hellaswag "$hellaswag"
step collect
"$revision_python" -B scripts/current/validate_revision.py "$out" --wikitext "$wikitext" \
    --lambada "$lambada" --hellaswag "$hellaswag" 2>&1 | tee -a "$out/logs/validate.log"
printf 'Formal revision passed at %s\n' "$(date -Is)"
