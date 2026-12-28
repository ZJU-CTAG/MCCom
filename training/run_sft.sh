#!/usr/bin/env bash
# Run from any directory. Only a completed full SPM cache may be reused.
set -euo pipefail
cd "$(dirname "$0")/.."
python_bin=training/.venv/bin/python
data_dir=preprocessed/stack_python_full_spm_sft_v1
output_dir=outputs/SLM_bf16_spm_sft
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
resume_args=()
if [[ $# == 2 && $1 == --resume && $2 =~ ^[1-9][0-9]*$ ]]; then
    checkpoint="$output_dir/checkpoint-$2"
    if [[ ! -f "$checkpoint/trainer_state.json" || ! -f "$data_dir/metadata.json" ]]; then
        echo "Missing checkpoint or prepared cache: $checkpoint, $data_dir" >&2
        exit 1
    fi
    resume_args=(--resume-from-checkpoint "$checkpoint")
elif [[ $# != 0 ]]; then
    echo "Usage: bash training/run_sft.sh [--resume STEP]" >&2
    exit 2
elif [[ -e "$output_dir" ]]; then
    echo "Output directory already exists: $output_dir" >&2
    exit 1
fi
if [[ ${#resume_args[@]} == 0 ]]; then
    "$python_bin" -m training.prepare --output "$data_dir" --workers 24 --resume
fi
exec "$python_bin" -m torch.distributed.run --standalone --nproc-per-node=8 \
    -m training.cpt --data "$data_dir" --output "$output_dir" --batch 8 --accum 1 --train "${resume_args[@]}"
