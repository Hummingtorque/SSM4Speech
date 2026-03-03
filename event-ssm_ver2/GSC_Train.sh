#!/bin/bash
# python
#SBATCH --mail-user=hmingtao@umich.edu
#SBATCH --mail-type=END
#SBATCH --job-name=gsc_train
#SBATCH --output=/nfs/turbo/coe-wluee/hmingtao/SSMnoJax/event-ssm_ver2/slurm_logs/%x_%j.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:2
#SBATCH --mem=48G
#SBATCH --time=02-12:00:00
#SBATCH --account=wluee98
#SBATCH --partition=spgpu
#SBATCH --gpu_cmode=shared

set -euo pipefail

WORKDIR="/nfs/turbo/coe-wluee/hmingtao/SSMnoJax/event-ssm_ver2"
GSC_DIR="/nfs/turbo/coe-wluee/hmingtao/SSMnoJax/event-ssm_ver2/data/GSC"
RESUME_CKPT=""
# Optional: restrict training/eval to a subset of label folders under ${GSC_DIR}.
# IMPORTANT: quote strings like 'yes'/'no'/'on'/'off' to avoid YAML boolean parsing.
# Example (10 labels):
# INCLUDE_LABELS="['yes','no','up','down','left','right','on','off','stop','go']"
INCLUDE_LABELS=""

cd "${WORKDIR}"

module load python/3.11
module load cuda/12.6

# Dependencies (snntorch required for GSC spike conversion)
python -m pip install --user --upgrade pip
python -m pip install --user --no-cache-dir -r requirements.txt
python -m pip install --user snntorch

export PYTHONUNBUFFERED=1
RUN_TAG="${SLURM_JOB_ID}_${SLURM_JOB_NAME}"

CMD=(python -u run_training.py data_dir="${GSC_DIR}" \
  +training.root="${GSC_DIR}" \
  ++output_dir="./outputs/${RUN_TAG}" \
  task.name=gsc-mel-classification model=GSC/medium \
  training.num_epochs=150 training.validate_on_test=false \
  training.per_device_batch_size=64 training.per_device_eval_batch_size=64 \
  training.num_workers=0 \
  training.cut_mix=0.0 \
  +training.mel_bins=64 \
  model.ssm.classification_mode=timepool model.ssm.pooling_mode=timepool model.ssm.pooling_stride=4 \
  +model.audio_encoder.use=true +model.audio_encoder.kernel_size=3 +model.audio_encoder.stride=1 \
  +training.use_log_mel=true \
  optimizer.ssm_base_lr=2e-05 optimizer.lr_factor=4 optimizer.warmup_epochs=10 ++optimizer.accumulation_steps=1 \
  +optimizer.label_smoothing=0.05 +optimizer.grad_clip_norm=0.5 \
  optimizer.ssm_weight_decay=0.0 optimizer.weight_decay=0.02)

if [[ -n "${INCLUDE_LABELS}" ]]; then
  CMD+=(+training.include_labels="${INCLUDE_LABELS}")
fi

if [[ -n "${RESUME_CKPT}" ]]; then
  CMD+=(+training.from_checkpoint="${RESUME_CKPT}")
fi

"${CMD[@]}"


