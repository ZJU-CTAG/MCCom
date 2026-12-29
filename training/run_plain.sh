#!/usr/bin/env bash
# Run the zero-LR smoke test, or explicitly start/resume the 2B run.
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-4,5,6,7}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_ALLOC_CONF=expandable_segments:True
python_bin=training/.venv/bin/python
cache=preprocessed/plain_2b
output=outputs/plain_2b
mkdir -p "$cache"
exec 9>"$cache/run.lock"
flock -n 9 || { echo 'Another BBPE run is active'; exit 1; }
case "${1:-}" in
  smoke) mkdir -p temp/plain_2b; output=temp/plain_2b/smoke; mode=(--smoke 5); prep=(--preview --workers 6);;
  train) [[ ! -e "$output" ]] || { echo 'Output exists. Use resume STEP.'; exit 1; }
         mode=(--train); prep=();;
  resume) [[ ${2:-} =~ ^[1-9][0-9]*$ && -s "$output/checkpoint-$2/trainer_state.json" ]] || exit 1
          mode=(--train --resume "$output/checkpoint-$2"); prep=();;
  *) echo 'Usage: bash training/run_plain.sh smoke | train | resume STEP'; exit 2;;
esac
IFS=, read -ra devices <<< "$CUDA_VISIBLE_DEVICES"
if [[ ! -s "$cache/tokenizer.json" ]]; then
    TOKENIZERS_PARALLELISM=true RAYON_NUM_THREADS=12 "$python_bin" -m training.plain_bbpe
fi
"$python_bin" -m training.plain_data "${prep[@]}"
"$python_bin" -c 'from training.pretrain import setup; setup()'
exec "$python_bin" -m torch.distributed.run --standalone --nproc-per-node="${#devices[@]}" \
    -m training.pretrain --batch "${BATCH:-8}" --output "$output" "${mode[@]}"
