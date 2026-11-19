#!/bin/bash
#SBATCH --job-name=recvis-pe-proj
#SBATCH --partition=P100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=08:00:00
#SBATCH --output=pe-projector-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
source .venv/bin/activate
export HF_HOME="$PWD/.cache/huggingface"
export TORCH_HOME="$PWD/.cache/torch"
export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1
DATA_DIR="${DATA_DIR:-data}"
python scripts/pe_preflight.py --model PE-Core-L-14-336 --data "$DATA_DIR"
python pe_stage.py --mode projector --data "$DATA_DIR" --device cuda --proxies \
  --batch-size "${BATCH_SIZE:-16}" --workers 4 --output "runs/pe-projector-${SLURM_JOB_ID}"
echo "COMPLETED: $PWD/runs/pe-projector-${SLURM_JOB_ID}/shots-500/submission.csv"
echo "16-shot control: $PWD/runs/pe-projector-${SLURM_JOB_ID}/shots-16/submission.csv"
