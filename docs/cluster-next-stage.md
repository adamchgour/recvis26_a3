# Run the next-stage experiments on Slurm

Two independent jobs cover PE-Core-G zero-shot inference and PE-Core-L regularized projection pilots. The projection job fits only labeled CIFAR training features. See [the research plan](next-stage-research.md) for the rationale.

## Update and prepare

Run on the cluster login node, in the existing repository/environment:

```bash
cd ~/3A/recvis26_a3
git pull --ff-only
source .venv/bin/activate
export HF_HOME="$PWD/.cache/huggingface"
export TORCH_HOME="$PWD/.cache/torch"
```

Keep the working **PyTorch 2.5.1+cu121 / torchvision 0.20.1** environment that passed the P100 test. Install the PE dependencies with the following command. The file pins OpenCLIP 3.2.0, which registers both PE checkpoints and supports this PyTorch version.

```bash
python -m pip install -r requirements-cluster-pe.txt
```

This command assumes the CUDA PyTorch build is already installed; `2.5.1+cu121` satisfies `==2.5.1`. For a fresh environment install the CUDA wheels first using the command that fixed the previous run:

```bash
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
```

Download weights on the login node before consuming GPU allocation (subject to your site's login-node network policy). This does not instantiate or train the model:

```bash
python scripts/pe_preflight.py --model PE-Core-bigG-14-448 --download-only
python scripts/pe_preflight.py --model PE-Core-L-14-336 --download-only
```

The L checkpoint is normally already cached. The giant checkpoint is a 9.68 GB download. The two jobs use the same cache via `HF_HOME`. [PE-G checkpoint files](https://huggingface.co/timm/PE-Core-bigG-14-448/tree/main)

## Submit both jobs

```bash
GIANT_JOB=$(sbatch --parsable scripts/pe_giant.slurm)
PROJ_JOB=$(sbatch --parsable scripts/pe_projector.slurm)
printf 'PE-G job: %s\nProjection job: %s\n' "$GIANT_JOB" "$PROJ_JOB"
squeue -u "$USER"
```

Scripts target partition P100, one GPU, four CPUs. PE-G requests 48 GB host RAM and a 24-hour limit; the projection job requests 24 GB and eight hours. Limits are reservations, not runtime promises. Adjust `--partition`, `--mem`, `--time` at `sbatch` if the site has different limits. A larger-memory GPU can be used without changing Python. No BF16 or FlashAttention requirement.

Logs:

```bash
tail -f "pe-giant-${GIANT_JOB}.log"
# Ctrl+C stops tail, not the Slurm job.
tail -f "pe-projector-${PROJ_JOB}.log"
```

Both jobs print measured images/second and remaining extraction time every ~1,024 images. Projection training follows extraction. PE-G may take longer than the original 6–12-hour planning budget on P100, especially with a small batch; use the measured ETA. Start with the provided batch sizes (G: 4, L: 16). If CUDA runs out of memory, rerun with `sbatch --export=ALL,BATCH_SIZE=1 scripts/pe_giant.slurm`. Batch size is part of the feature cache identity, so this change re-extracts features. If a job is only interrupted/times out, resubmit the same script/settings and its new run directory will reuse completed cache blocks. Do not delete `.cache/pe-stage`. Failed run directories are retained.

## Outputs

With the default cluster checkout, files appear under `/home/infres/achgour-23/3A/recvis26_a3/runs/`:

- `pe-giant-JOBID/submission.csv`: **first candidate to submit**; PE-G zero-shot.
- `pe-projector-JOBID/shots-500/submission.csv`: adapted PE-L, 500 source examples/class, fixed 25% projection update.
- `pe-projector-JOBID/shots-16/submission.csv`: inexpensive-supervision control, same fixed update.
- `pe-projector-JOBID/zero-shot/submission.csv`: same-run frozen PE-L reference.
- `pe-projector-JOBID/shots-{16,500}/full-update/submission.csv`: full adaptation endpoints for analysis, not automatically selected for submission.

Each candidate has validation/test score archives, metrics and submission checksum. The parent has `run.json`, source snapshots, `encoder.json`, `completion.json` or `failure.json`. Projection candidates also retain the learned/original weights, frozen bias, text prototypes, source IDs and training-loss history. Parent provenance applies to all child candidates. Results are retained locally on the cluster and are not committed automatically.

The projection pilot uses [ProLIP](https://arxiv.org/abs/2410.05270) as inspiration. It caches features just before the visual projection and freezes the backbone, text tower and bias. It uses 500 AdamW steps at LR 1e-4 with no weight decay. The loss combines cross-entropy at the pretrained logit scale (capped at 100) with `1.0 * sum((W-W_initial)^2)`. Source subsets are deterministic and balanced. Conservative candidates use `W_initial + 0.25*(W_trained-W_initial)`. Metrics include fixed posterization and blur diagnostics on the same 1,000 labeled validation images. These measure sensitivity to the chosen transformations. Use the same-run frozen reference for comparisons because the new extraction uses FP16 visual weights.

## PE-G + existing SigLIP ensemble

Once PE-G finishes, reuse SO400M's saved score files. If those exist only on your laptop, transfer the two `.npz` score archives into `runs/siglip2-so400m-zero-full/` on the cluster first; no new SO400M inference is needed.

```bash
python ensemble.py --pe "runs/pe-giant-${GIANT_JOB}" \
  --siglip runs/siglip2-so400m-zero-full \
  --output "runs/pe-giant-siglip-${GIANT_JOB}"
```

This uses the same fixed 50/50 normalized score blend as the existing 95.999% baseline. Submission: `runs/pe-giant-siglip-JOBID/submission.csv`. No score improvement is assumed. Keep the previous best submission unchanged, and avoid uploading every pilot simply because its clean score improved.

## Verification

Local CPU tests cover both command-line modes, shift diagnostics, submission ordering, score agreement, and cache recovery and reuse. Shape checks with the pinned OpenCLIP and timm packages confirm that both PE models have the expected visual projection layout. Checkpoint inference, throughput and peak CUDA memory will be measured on the cluster.

## SigLIP 2 Giant at 256px

Run from the cluster checkout. Keep the PyTorch CUDA build from the PE jobs and install the SigLIP tokenizer dependencies. The two PE run directories must contain their validation and test scores.

```bash
cd ~/3A/recvis26_a3
git pull --ff-only
source .venv/bin/activate
python -m pip install -r requirements-cluster-pe.txt 'transformers==4.57.6' 'sentencepiece==0.2.3'
sbatch scripts/siglip_giant.slurm
```

The job uses cluster cache `.cache/huggingface`. On its first run it downloads one ~7.49 GB checkpoint and the tokenizer. If only the login node has network access, prefetch before submitting.

```bash
HF_HOME="$PWD/.cache/huggingface" python scripts/pe_preflight.py \
  --model ViT-gopt-16-SigLIP2-256 --weights webli --download-only
```

The planned CSV is `runs/pe-giant-siglip-giant-pel-JOBID/submission.csv`. It weights PE-G and SigLIP Giant at 42.5% each and frozen PE-L at 15%. The standalone SigLIP artifact is `runs/siglip-giant-JOBID/submission.csv`. Monitor `siglip-giant-JOBID.log` for measured throughput. The GPU allocation limit is eight hours. If either PE score directory has a different name, pass its path with `PE_G_RUN` or `PE_L_RUN` in the environment at submission time. The checkpoint uses WebLI weights and native 256px preprocessing. [Model card](https://huggingface.co/timm/ViT-gopt-16-SigLIP2-256)
