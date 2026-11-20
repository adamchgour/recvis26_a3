#!/bin/bash
#SBATCH --job-name=recvis-siglip-g
#SBATCH --partition=P100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=siglip-giant-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
source .venv/bin/activate
export HF_HOME="$PWD/.cache/huggingface"
export TORCH_HOME="$PWD/.cache/torch"
export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1
DATA_DIR="${DATA_DIR:-data}"
PE_G_RUN="${PE_G_RUN:-runs/pe-giant-1112660}"
PE_L_RUN="${PE_L_RUN:-runs/pe-core-l14-1111470}"
for run in "$PE_G_RUN" "$PE_L_RUN"; do
  for split in validation test; do
    if [[ ! -r "$run/${split}_scores.npz" ]]; then
      echo "Missing $run/${split}_scores.npz. Copy the saved score archives or set PE_G_RUN and PE_L_RUN." >&2
      exit 1
    fi
  done
done
SIG_G_RUN="runs/siglip-giant-${SLURM_JOB_ID}"
FINAL_RUN="runs/pe-giant-siglip-giant-pel-${SLURM_JOB_ID}"

python scripts/pe_preflight.py --model ViT-gopt-16-SigLIP2-256 --weights webli --data "$DATA_DIR"
python pe_stage.py --mode siglip-giant --data "$DATA_DIR" --device cuda \
  --batch-size "${BATCH_SIZE:-8}" --workers 4 --output "$SIG_G_RUN"
python ensemble.py --data "$DATA_DIR" --pe "$PE_G_RUN" --siglip "$SIG_G_RUN" \
  --pe-l "$PE_L_RUN" --output "$FINAL_RUN"
echo "COMPLETED: $PWD/$FINAL_RUN/submission.csv"
