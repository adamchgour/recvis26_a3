# Experiment log

## 2026-11-17 — initial repository and low-compute pilots

Data audit passed: 50,000 train, 10,000 validation, 51,077 test images, all 32x32 RGB uint8. Both labeled splits are balanced; test IDs match the supplied sample. Checksums are in `data_audit.json`.

All pilots use seed 42 and the same deterministic random subset of 2,000 validation images. Ridge probes fit on 2,000 training images, with alpha chosen from 0.01, 0.1, 1, 10, 100 using that validation subset. CLIP has no CIFAR training. No hidden test labels were accessed, no competition test inference or Kaggle upload has been performed in these pilots.

| Run | Pretrained encoder / method | Clean validation accuracy |
|---|---|---:|
| resnet18-ridge-pilot | timm ResNet-18 `a1_in1k`, ridge | 83.25% |
| dinov2-ridge-pilot | DINOv2 ViT-S/14 `lvd142m`, ridge | **96.35%** |
| clip-zero-pilot | OpenCLIP ViT-B/32 `laion2b_s34b_b79k`, five prompts | 93.10% |
| clip-photo-pilot | Same CLIP, photo prompt only | 93.45% |

These are **subset pilot results**, not full-data benchmarks or competition scores. The two CLIP settings differ by only seven correct predictions; do not infer a target-domain preference from this. DINOv2's strong source result justifies the next full-data trial, while zero-shot CLIP remains a plausible complementary model under synthetic shift.

Run metadata, metrics, and encoder specifications are archived in `records/`. Local `runs/` contains exact Python source snapshots, fitted heads and validation score arrays. Metadata records the starter Git revision plus dirty status and source hashes because code was developed before committing. The tested local dependency versions are in `requirements-lock-macos.txt`.

Runtime fields include cache loading and evaluation. Pilots ran on CPU with some concurrent execution, so timings are not controlled throughput benchmarks. The photo-only CLIP ablation reused image features and therefore finished much faster than its first run; this is not an inference-speed improvement.

### Decisions

1. First T4 trial: DINOv2-S/14 at 224px, all 50,000 training images and all 10,000 validation images, then generate a full submission.
2. Second: full-validation/full-test zero-shot CLIP; retain both photo and fixed mixed-style prompts for comparison without target-label tuning.
3. Third: a CLIP ridge probe using cached image embeddings; compare its class errors with DINOv2 before ensembling.
4. Next model candidates: DINOv3 and SigLIP 2 base, subject to checkpoint access/license review and compute measurements.
5. Later training candidates: LP-FT and WiSE-FT, plus the supervised AugMix control. These have not been run yet.

### Reproduction

```bash
python experiment.py --encoder resnet18 --limit 2000 --batch-size 32 --output runs/resnet18-ridge-pilot --proxies
python experiment.py --encoder timm --limit 2000 --batch-size 32 --output runs/dinov2-ridge-pilot
python experiment.py --encoder clip --method zero-shot --limit 2000 --batch-size 32 --output runs/clip-zero-pilot
python experiment.py --encoder clip --method zero-shot --prompts photo --limit 2000 --batch-size 32 --output runs/clip-photo-pilot
python scripts/summarize.py
```

Use new output directory names if originals already exist. Default cache location is local `.cache/features`; downloading weights may require network access. No scheduler assumptions beyond an optional Slurm template have been made. Cluster hardware was described as T4 or somewhat stronger; scheduler, access details, and GPU-hour budget remain unspecified.

## Kaggle ledger

No submissions yet. For each eventual upload, record: run name, submission file SHA-256, UTC upload time, public score, and notes. Preserve unsuccessful experiments too; do not retrospectively remove them from the record.

### ResNet sensitivity diagnostics

| Fixed validation transform | Accuracy |
|---|---:|
| grayscale | 65.45% |
| posterize | 67.60% |
| blur | 53.80% |
| contrast | 82.55% |

These transformations were applied to the same 2,000 validation images without refitting the head. They measure sensitivity to the chosen operations, not synthetic-domain accuracy. Only ResNet has these diagnostics in the initial pilots.

## 2026-11-17 — first full-data submission baseline

Run: `dinov2-s14-full-baseline`. Frozen DINOv2 ViT-S/14 (`vit_small_patch14_dinov2.lvd142m`) at 224px with a ridge classifier fitted on all 50,000 training images. Regularization selected on the separate 10,000-image validation set: alpha **0.01**. Full validation accuracy: **96.79%**. This remains source-domain accuracy, not a synthetic-test score.

Executed on the Mac GPU (MPS), batch size 64, seed 42, in 22.6 minutes. The original CPU-only probe was sandbox-limited; MPS is available outside the sandbox.

Generated `runs/dinov2-s14-full-baseline/submission.csv`: all 51,077 test IDs in sample order, integer labels 0–9, verified against saved model scores. SHA-256: `5941101f7bc2b1ce800029f0f4c261df2f8fd6763e6152b71effc3110ab62efb`. No Kaggle upload has been performed; score pending. The CSV and score arrays stay local; metadata and verification are versioned.

```bash
HF_HUB_OFFLINE=1 python experiment.py --encoder timm --device mps --batch-size 64 --workers 0 --output runs/dinov2-s14-full-baseline --submit
```

Use a new output directory when reproducing; use `--device cuda` on the T4 cluster.
