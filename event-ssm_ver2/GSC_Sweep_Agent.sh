#!/bin/bash
#SBATCH --mail-user=hmingtao@umich.edu
#SBATCH --mail-type=END
#SBATCH --job-name=gsc_sweep_agent
#SBATCH --output=/nfs/turbo/coe-wluee/hmingtao/SSMnoJax/event-ssm_ver2/slurm_logs/%x_%A_%a.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:1
#SBATCH --mem=24G
#SBATCH --time=01-12:00:00
#SBATCH --account=wluee98
#SBATCH --partition=spgpu
#SBATCH --gpu_cmode=shared

set -euo pipefail

WORKDIR="/nfs/turbo/coe-wluee/hmingtao/SSMnoJax/event-ssm_ver2"
cd "${WORKDIR}"

module load python/3.11
module load cuda/12.6

# Avoid wandb agent "latin-1" codec error on output (emoji/non-ASCII).
export LANG=en_US.UTF-8
export LC_ALL=en_US.UTF-8
export PYTHONIOENCODING=utf-8

# Keep runtime env consistent with the training scripts.
# Set SKIP_PIP_INSTALL=0 to force reinstall/upgrade dependencies.
SKIP_PIP_INSTALL="${SKIP_PIP_INSTALL:-1}"
if [[ "${SKIP_PIP_INSTALL}" == "1" ]]; then
  echo "[*] SKIP_PIP_INSTALL=1 -> skip pip install to reduce startup overhead."
else
  python -m pip install --user --upgrade pip
  python -m pip install --user --no-cache-dir -r requirements_minimal.txt
  # Force upgrade wandb to avoid "latin-1" codec bug with emoji output in old versions
  python -m pip install --user --upgrade "wandb>=0.25.0"
fi

export PYTHONUNBUFFERED=1

# Guardrail: avoid inheriting an invalid WANDB_API_KEY from submit shell.
# Let wandb resolve credentials from ~/.netrc instead.
if [[ -n "${WANDB_API_KEY:-}" ]]; then
  echo "[warn] Unsetting inherited WANDB_API_KEY; using ~/.netrc credentials."
  unset WANDB_API_KEY
fi

# Default sweep from latest creation (can be overridden by arg1).
# Usage:
#   sbatch GSC_Sweep_Agent.sh
#   sbatch GSC_Sweep_Agent.sh hmingtao-university-of-michigan/SSMnoJax-event-ssm_ver2/0jknjbfr
#   sbatch GSC_Sweep_Agent.sh hmingtao-university-of-michigan/SSMnoJax-event-ssm_ver2/0jknjbfr 3
DEFAULT_SWEEP_PATH="hmingtao-university-of-michigan/SSMnoJax-event-ssm_ver2/0jknjbfr"
SWEEP_PATH="${1:-${DEFAULT_SWEEP_PATH}}"
DEFAULT_AGENT_COUNT=3
AGENT_COUNT="${2:-${DEFAULT_AGENT_COUNT}}"

python -m wandb agent --count "${AGENT_COUNT}" "${SWEEP_PATH}"
