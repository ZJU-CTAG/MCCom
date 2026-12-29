#!/usr/bin/env bash
# Use only the official model prepared by training.boundless_train.
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-4,5,6,7}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_ALLOC_CONF=expandable_segments:True
python_bin=training/.venv/bin/python
cache=preprocessed/boundless_2b
output=outputs/boundless_2b
[[ -s "$cache/boundless.model" ]] || { echo 'Missing boundless.model. See training/README.md'; exit 1; }
exec 9>"$cache/run.lock"
flock 9
case "${1:-}" in
  smoke) mkdir -p temp/boundless_2b; output=temp/boundless_2b/smoke; mode=(--smoke 5); prep=(--preview --workers 6);;
  train) [[ ! -e "$output" ]] || { echo 'Output exists. Use resume STEP.'; exit 1; }
         mode=(--train); prep=();;
  resume) [[ ${2:-} =~ ^[1-9][0-9]*$ && -s "$output/checkpoint-$2/trainer_state.json" ]] || exit 1
          mode=(--train --resume "$output/checkpoint-$2"); prep=();;
  *) echo 'Usage: bash training/run_boundless.sh smoke | train | resume STEP'; exit 2;;
esac
IFS=, read -ra devices <<< "$CUDA_VISIBLE_DEVICES"
"$python_bin" -m training.plain_data --boundless "${prep[@]}"
"$python_bin" -c 'from training.pretrain import setup; setup(True)'
exec "$python_bin" -m torch.distributed.run --standalone --nproc-per-node="${#devices[@]}" \
    -m training.pretrain --boundless --batch "${BATCH:-8}" --output "$output" "${mode[@]}"
