#!/bin/bash
#SBATCH --job-name=recvis-pe-g
#SBATCH --partition=P100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=pe-giant-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
source .venv/bin/activate
export HF_HOME="$PWD/.cache/huggingface"
export TORCH_HOME="$PWD/.cache/torch"
export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1
DATA_DIR="${DATA_DIR:-data}"
python scripts/pe_preflight.py --model PE-Core-bigG-14-448 --data "$DATA_DIR"
python pe_stage.py --mode giant --data "$DATA_DIR" --device cuda \
  --batch-size "${BATCH_SIZE:-4}" --workers 4 --output "runs/pe-giant-${SLURM_JOB_ID}"
echo "COMPLETED: $PWD/runs/pe-giant-${SLURM_JOB_ID}/submission.csv"
