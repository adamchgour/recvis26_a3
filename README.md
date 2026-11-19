# Synthetic CIFAR-10: reproducible domain-shift experiments

Classify the ten CIFAR-10 categories when training/validation are natural CIFAR images and the competition test images are synthetic. **Clean validation accuracy does not establish target-domain performance.** This repository keeps the course starter and adds reproducible frozen-feature experiments, research notes, and a T4-oriented experiment plan.

## Setup

Use Python 3.12 (the tested local version); create an isolated environment:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
```

For a GPU cluster, install the appropriate CUDA build of PyTorch first. `requirements-lock-macos.txt` records the exact local environment; it is not a portable CUDA lockfile. Install `jupyterlab` separately if using the original `main_notebook.ipynb`.

Place `train.npz`, `validation.npz`, `test.npz`, and `sample_submission.csv` in `data/`. Images, downloaded weights, caches, and run artifacts are ignored by Git. Never upload competition data. Class order is airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck (0–9).

```bash
python scripts/audit_data.py
```

## Recommended first experiments

Every output directory must be new; existing experiments are never silently overwritten. `--limit 2000` randomly selects up to 2,000 examples **from each labeled split**, using a fixed seed. Omit it for full experiments. `--submit` always predicts the complete test set.

```bash
# Cheap frozen ImageNet baseline; no backbone training
python experiment.py --encoder resnet18 --limit 2000 --output runs/resnet18-pilot

# Modern self-supervised features at a modest 224px resolution
python experiment.py --encoder timm --output runs/dinov2-s14 --submit

# Broad pretrained image-text model; no fitting on CIFAR labels
python experiment.py --encoder clip --method zero-shot --output runs/clip-zero --submit

# Photo-only prompt ablation (image feature cache is reused)
python experiment.py --encoder clip --method zero-shot --prompts photo --output runs/clip-photo

# Train a ridge classifier on the same frozen CLIP image features
python experiment.py --encoder clip --method ridge --output runs/clip-ridge --submit
```

Weights download on first use into `.cache/`. `scripts/download_weights.py {resnet18,dinov2,clip}` can prefetch them on a network-enabled machine. After downloading, `HF_HUB_OFFLINE=1` avoids network checks. Use `--device cuda --batch-size 64 --workers 4` on a T4, reduce batch size on OOM. Auto device selection tries CUDA, MPS, then CPU. CLIP uses its checkpoint's own input size and transform; `--image-size` applies to timm encoders.

`--proxies` adds fixed grayscale, posterize, blur, and contrast validation diagnostics. These are **not** the target distribution or CIFAR-10-C. Ridge regularization is selected on clean validation only. Ridge minimizes summed squared loss with L2 penalty and an unpenalized intercept; it is a linear classifier, not logistic-regression probing.

## Supervised starter and augmentation control

```bash
python main.py --data data --output runs/resnet18-standard --epochs 50 --device cuda
python main.py --data data --output runs/resnet18-augmix --epochs 50 --augmentation augmix --device cuda
python main.py --data data --output runs/resnet18-imagenet --pretrained --linear-probe --epochs 10 --device cuda
```

The AugMix option applies the torchvision transform without the paper's consistency loss. Treat this as an augmentation ablation. Linear probing keeps backbone BatchNorm statistics frozen. The original notebook remains available, but the CLI is the tracked experiment workflow.

## Experiment tracking

- `run.json`: command, seed, settings, data SHA-256, package versions, Git revision/status, source hashes.
- `source/`: snapshot of Python source at launch, including uncommitted edits.
- `encoder.json`: preprocessing, parameter count, device and prompts (frozen-feature runs).
- `metrics.json`: validation metrics, ridge sweep, proxy results if requested, elapsed time.
- `head.npz`, `validation_scores.npz`, optional `test_scores.npz` and `submission.csv` for feature runs.
- `model.pth`, `history.csv`, `submission.csv` for supervised runs.
- `failure.json`: failure details for frozen-feature runs.

Feature cache keys include dataset hash, model identity, preprocessing, package versions, source hash, subset and seed. They are reused across ridge settings and prompt choices. Keep small summaries under version control:

```bash
python scripts/summarize.py
```

See [experiment log](experiments/README.md), [results](experiments/results.csv), and [research and compute plan](docs/research.md). Record Kaggle results separately from validation. No Kaggle submission is uploaded automatically.

## Cluster and GitHub

For the PE-Core-G and PE-Core-L projection runs, use the [P100 Slurm guide](docs/cluster-next-stage.md) and its pinned dependencies.

`scripts/cluster.slurm` is a one-GPU template; adapt account/partition and environment to your site before using `sbatch`. A T4 is sufficient for small/base frozen-feature trials. No cluster connection or job submission is configured yet.

Project repository: [adamchgour/recvis26_a3](https://github.com/adamchgour/recvis26_a3) (private). `origin` points to this repository; `upstream` preserves the course starter. GitHub CI runs data-free tests and does not download pretrained weights. The original MIT license and course attribution are preserved.

## Challenge constraints and attribution

The supplied challenge permits open-source models, pretrained checkpoints, and external data when documented in the report. It prohibits proprietary/API-only models and obtaining, reconstructing, or manually annotating hidden test labels. These are challenge requirements from the starter, not additional requests from the user. All implemented model methods run locally using open pretrained checkpoints; see research notes for their sources. Pretraining datasets may contain benchmark overlap that we cannot audit here.

Starter: [RecVis 2026 assignment](https://github.com/fcendra-enpc/recvis26_a3), adapted from [RecVis 2024](https://github.com/willowsierra/recvis24_a3). Source dataset: [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html), Alex Krizhevsky, Vinod Nair, Geoffrey Hinton.

## ResNet versus SigLIP 2 follow-up

The CLIP zero-shot submission scored **89.474% (55th)** according to the user's Kaggle result, compared with approximately 79% for DINOv2. These competition results are recorded separately from clean validation.

Matched, bounded ResNet runs (from scratch, 32px, full training split):

```bash
python main.py --output runs/resnet18-standard-20ep --epochs 20 --lr 0.001 --weight-decay 0.0005 --cosine --batch-size 256 --workers 2 --device mps
python main.py --output runs/resnet18-augmix-20ep --epochs 20 --lr 0.001 --weight-decay 0.0005 --cosine --batch-size 256 --workers 2 --device mps --augmentation augmix
```

`history.csv` and `best_state.pth` are written each epoch. The final model restores the best validation epoch before test inference. These intermediate files are recovery artifacts, not a full optimizer-resume implementation. Use `--device cuda` on the cluster.

SigLIP 2 is supported through the existing OpenCLIP backend, using its own model-specific preprocessing and tokenizer:

```bash
python scripts/download_weights.py siglip2
HF_HUB_OFFLINE=1 python experiment.py --encoder clip --clip-model ViT-B-16-SigLIP2 --clip-weights webli --method zero-shot --prompts ensemble --device mps --batch-size 32 --output runs/siglip2-zero-full --submit
```

The saved zero-shot scores are cosine similarities, not probabilities. No CIFAR classifier fitting is used. See the experiment log for actual outcomes; a method's name or clean validation score does not establish a competition improvement.
