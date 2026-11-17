#!/bin/bash
#SBATCH --job-name=recvis-probe
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=recvis-%j.log
set -euo pipefail
# Submit from the repository root. Add your site's partition/account directives.
# Install a cluster-compatible CUDA PyTorch build into .venv before submitting.
source .venv/bin/activate
export HF_HOME="$PWD/.cache/huggingface"
export TORCH_HOME="$PWD/.cache/torch"
export OMP_NUM_THREADS=4
python experiment.py --encoder timm --device cuda --batch-size 64 --workers 4 \
  --output "runs/dinov2-s14-${SLURM_JOB_ID}" --submit
