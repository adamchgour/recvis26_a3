#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HOME="$PWD/.cache/huggingface"
export TORCH_HOME="$PWD/.cache/torch"
.venv/bin/python -u experiment.py --encoder clip --clip-model ViT-SO400M-14-SigLIP2 --clip-weights webli --method zero-shot --prompts ensemble --device mps --batch-size 16 --workers 0 --output runs/siglip2-so400m-zero-full --submit
.venv/bin/python scripts/finish_zero_shot_run.py runs/siglip2-so400m-zero-full
.venv/bin/python scripts/summarize.py
