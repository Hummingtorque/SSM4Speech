#!/bin/bash
# MSWC microset training (gating / no-gating, 100 epoch).
# lambda_scalar_values = per-layer mean Lambda from mswc_train_44110659.out (6 layers).
# Optimizations vs baseline (20ep no-gate ~85.8% val): SpecAugment + mixup, longer warmup for 100ep, label_smoothing + grad_clip.
# Submit: sbatch MSWC_Train.sh          (default: gating on)
#         USE_GATE=false sbatch MSWC_Train.sh
#         EPOCHS=50 LANGUAGE=es sbatch MSWC_Train.sh
#SBATCH --mail-user=hmingtao@umich.edu
#SBATCH --mail-type=END
#SBATCH --job-name=mswc_train
#SBATCH --output=/nfs/turbo/coe-wluee/hmingtao/SSMnoJax_backbone_newdatasets/event-ssm_ver2/slurm_logs/%x_%j.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=02-12:00:00
#SBATCH --account=wluee98
#SBATCH --partition=spgpu
#SBATCH --gpu_cmode=shared

set -euo pipefail

WORKDIR="/nfs/turbo/coe-wluee/hmingtao/SSMnoJax_backbone_newdatasets/event-ssm_ver2"
MSWC_DIR="${WORKDIR}/data/mswc/mswc_microset"
LANGUAGE="${LANGUAGE:-en}"  # en or es
EPOCHS="${EPOCHS:-100}"
USE_GATE="${USE_GATE:-true}"  # true or false
RUN_TAG="${SLURM_JOB_ID}_${SLURM_JOB_NAME}_${LANGUAGE}_gate-${USE_GATE}_ep-${EPOCHS}"

cd "${WORKDIR}"
mkdir -p slurm_logs

module load python/3.11
module load cuda/12.6

# Prefer minimal dependency set to reduce environment conflicts.
python -m pip install --user --upgrade pip
python -m pip install --user --no-cache-dir -r requirements_minimal.txt

export PYTHONUNBUFFERED=1

# Optimizations: SpecAugment + mixup (like GSC); longer warmup for 100ep; label_smoothing + grad_clip for stability.
python -u run_training.py data_dir="${MSWC_DIR}" \
  +training.root="${MSWC_DIR}" \
  ++output_dir="./outputs/${RUN_TAG}" \
  task.name=mswc-microset-mel-classification model=shd/tiny \
  +training.language="${LANGUAGE}" \
  training.num_epochs="${EPOCHS}" \
  training.per_device_batch_size=64 training.per_device_eval_batch_size=64 \
  training.num_workers=2 \
  +training.mel_bins=64 training.pad_unit=512 \
  +training.specaugment_prob=0.3 +training.freq_mask_param=6 +training.time_mask_param=15 +training.num_masks=1 \
  +training.mixup_alpha=0.1 +training.mixup_prob=0.2 \
  +model.audio_encoder.use=true +model.audio_encoder.kernel_size=3 +model.audio_encoder.stride=1 \
  +model.ssm.input_gate="${USE_GATE}" +model.ssm.input_gate_rank=0 +model.ssm.input_gate_mode=sigmoid +model.ssm.input_gate_min=0.0 \
  model.ssm.lambda_scalar_per_layer=true \
  +model.ssm.lambda_scalar_values=[-0.968972,-0.970509,-0.970361,-0.881012,-0.880527,-0.865415] \
  model.ssm.lambda_scalar_trainable=true \
  +training.use_log_mel=true \
  model.ssm.classification_mode=timepool model.ssm.pooling_mode=timepool model.ssm.pooling_stride=4 \
  optimizer.ssm_base_lr=2e-5 optimizer.lr_factor=4 optimizer.warmup_epochs=10 \
  optimizer.ssm_weight_decay=0.0 optimizer.weight_decay=0.02 \
  +optimizer.label_smoothing=0.05 +optimizer.grad_clip_norm=0.5
