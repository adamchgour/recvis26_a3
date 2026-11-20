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

| Run | Competition accuracy | Rank | Source |
|---|---:|---:|---|
| dinov2-s14-full-baseline | approximately 79% | 57th | User-reported on 2026-11-17 |
| clip-zero-full-baseline | 89.474% | 55th | User-reported on 2026-11-17 |
| resnet18-standard-20ep | approximately 45% | not supplied | User-reported on 2026-11-17 |
| siglip2-zero-full | approximately 90% | not supplied | User-reported on 2026-11-17 |

Exact upload time, Kaggle submission ID, and unrounded score were not supplied. The user also reported approximately 88% immediately above and 98% at the top; these are context, not independently verified results. Preserve unsuccessful experiments alongside successful ones.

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

Generated `runs/dinov2-s14-full-baseline/submission.csv`: all 51,077 test IDs in sample order, integer labels 0–9, verified against saved model scores. SHA-256: `5941101f7bc2b1ce800029f0f4c261df2f8fd6763e6152b71effc3110ab62efb`. The user subsequently uploaded this baseline and reported approximately 79% accuracy (57th place). The CSV and score arrays stay local; metadata and verification are versioned.

```bash
HF_HUB_OFFLINE=1 python experiment.py --encoder timm --device mps --batch-size 64 --workers 0 --output runs/dinov2-s14-full-baseline --submit
```

Use a new output directory when reproducing; use `--device cuda` on the T4 cluster.

## 2026-11-17 — responding to the synthetic-domain gap

The DINOv2 baseline scored 96.79% on source validation but approximately 79% on the competition, a gap of about 17.8 percentage points. This is evidence that clean CIFAR accuracy is an insufficient model-selection criterion for this task, not proof of a particular cause.

Next experiment: frozen OpenCLIP ViT-B/32 (`laion2b_s34b_b79k`) zero-shot classification, using the existing fixed five-template prompt ensemble (photo, drawing, rendering, toy, close-up photo). No CIFAR labels fit the classifier, no target labels are used, and no test-time adaptation is performed. The hypothesis is that broad image-text pretraining transfers better than a classifier fitted to source images; this must be tested through a competition score. The ensemble is selected as a predeclared synthetic-style coverage experiment, not because its clean pilot score was higher (it was slightly lower than photo-only).

### Completed CLIP submission

Run: `clip-zero-full-baseline`. Full validation accuracy: **93.70%** on all 10,000 validation images. No train labels were used for fitting or prompt selection. Executed on MPS in 6.6 minutes, batch size 64, seed 42.

Submission: `runs/clip-zero-full-baseline/submission.csv`, verified to contain all 51,077 test IDs in the expected order and integer labels 0–9. SHA-256: `1d90a3c2401c66ff9da84a4215c0f70f7c6d441f91a6f8f393c52dc657251e4a`. The user subsequently reported a competition accuracy of **89.474%**, rank **55th**. No upload was performed by the agent.

CLIP and DINOv2 agree on 78.76% of test predictions. Disagreement indicates different predictions, not evidence that either is correct. Despite the lower clean validation accuracy, this submission tests the hypothesis of better synthetic-domain transfer. Record the actual competition result before drawing conclusions.

```bash
HF_HUB_OFFLINE=1 python experiment.py --encoder clip --method zero-shot --prompts ensemble --device mps --batch-size 64 --workers 0 --output runs/clip-zero-full-baseline --submit
```

Exact prompt templates, transform, package versions, source and data hashes, validation confusion matrix, and file verification are in `experiments/records/clip-zero-full-baseline/`. The CSV and full score arrays remain local.

## 2026-11-17 — ResNet augmentation comparison, then SigLIP 2

Predeclared ResNet protocol: two from-scratch CIFAR-stem ResNet-18 runs, standard crop/flip versus torchvision AugMix (without JSD consistency loss). Both use all 50,000 training examples, the supplied separate 10,000 validation examples, seed 42, 32px inputs, AdamW LR 0.001, weight decay 0.0005, batch size 256, and a 20-epoch cosine schedule. Select the best epoch by clean validation accuracy. This bounded budget is not a convergence claim or a reproduction of a published ResNet/AugMix result. Save history and best weights after every epoch.

Then evaluate zero-shot SigLIP 2 Base/16 at 224px, OpenCLIP model `ViT-B-16-SigLIP2`, weights `webli`, checkpoint `timm/ViT-B-16-SigLIP2`. Use the same fixed five-template prompt ensemble as CLIP, without fitting on CIFAR labels. The checkpoint provides its own tokenizer (64-token context) and squash/bicubic/0.5-normalization image transform. Classification uses normalized image/text similarities; the shared positive logit scale, shared bias, and sigmoid are monotonic and do not change top-1 class selection. Scores saved here are similarities, not calibrated probabilities.

Sources: [converted checkpoint and usage](https://huggingface.co/timm/ViT-B-16-SigLIP2), [original Google model](https://huggingface.co/google/siglip2-base-patch16-224), [paper](https://arxiv.org/abs/2502.14786). Pretraining data: WebLI. Checkpoint license: Apache-2.0. Results and competition improvement will only be claimed once measured; competition scores require user uploads.

### Completed standard ResNet-18 (20 epochs)

Full validation accuracy: **91.11%**, selected at epoch 19. Trained from scratch on all 50,000 images with the predeclared standard-augmentation protocol. Runtime: 67.2 minutes on MPS including validation and test inference. Verified submission: `runs/resnet18-standard-20ep/submission.csv` (51,077 rows). Competition score pending; clean accuracy is below CLIP (93.70%) and DINOv2 (96.79%), so no improvement is claimed. The matched AugMix run is still in progress; SigLIP 2 is queued after it.

### Standard ResNet competition result

The user reported approximately **45%** competition accuracy for `resnet18-standard-20ep`, versus 91.11% source validation: a gap of approximately 46.1 percentage points. This particular from-scratch model transfers poorly to the synthetic domain. It does not establish that every CNN or pretrained ResNet will perform similarly. Keep it as a negative control; do not prioritize more source-only tuning. Finish the already-running matched AugMix experiment and then the queued SigLIP 2 evaluation.

### Completed AugMix and SigLIP 2 follow-up

- `resnet18-augmix-20ep`: validation accuracy **91.45%**, runtime 65.5 minutes on MPS; verified submission `runs/resnet18-augmix-20ep/submission.csv`, SHA-256 `cddb04f9f5c363fa974c53e9ab2a5e1783835e71cc049a2f9e037b6f4f75d4e3`.
- `siglip2-zero-full`: validation accuracy **94.74%**, runtime 29.7 minutes on MPS; verified submission `runs/siglip2-zero-full/submission.csv`, SHA-256 `938646cb1833b37216860f3d36d8b681eaea0a147bd228b39b9a97d335327cd9`.

AugMix improves clean validation by **0.34 percentage points** over matched standard ResNet (91.11% → 91.45%). SigLIP 2 improves clean validation by **1.04 percentage points** over CLIP zero-shot (93.70% → 94.74%). Neither comparison establishes synthetic-domain improvement: both new competition scores are pending user uploads. The ResNet 45% result is a reminder not to use clean accuracy as a target-domain guarantee. Both complete submission files contain 51,077 IDs in sample order and integer labels 0–9. No automatic Kaggle upload was made.

### SigLIP 2 competition feedback

The user reported approximately **90%** for `siglip2-zero-full`, versus CLIP's **89.474%**. The approximate gain is **0.5 percentage points**; the exact SigLIP score and rank were not supplied. SigLIP 2 is the current best reported model, but the rounded score does not support a precise improvement estimate. No submissions remain for the user on 2026-11-17. AugMix competition accuracy remains unknown. No additional training or submission was launched in response to this report.

## 2026-11-18 — queued larger SigLIP 2

Model: `ViT-SO400M-14-SigLIP2`, WebLI pretrained, 224px, using the checkpoint's own preprocessing and tokenizer. Source: https://huggingface.co/timm/ViT-SO400M-14-SigLIP2 (Apache-2.0). Larger than the previously tested Base/16 model. Same fixed five-template zero-shot ensemble; no CIFAR fitting. Batch size 16 on MPS to limit memory consumption. Full validation and all test predictions, followed automatically by submission verification and result archiving.

Launch: `bash scripts/run_siglip2_so400m.sh`. Output: `runs/siglip2-so400m-zero-full/submission.csv`. Initial rough runtime estimate: 2–5 hours plus checkpoint download, extrapolated from the 29.7-minute Base/16 run; not a measured SO400M benchmark. Larger does not guarantee a better competition score.

### Completed siglip2-so400m-zero-full

Validation accuracy: **97.75%**. Runtime: 167.8 minutes. Verified 51,077 predictions in `runs/siglip2-so400m-zero-full/submission.csv`. Competition score pending; no target-domain improvement is claimed.

## 2026-11-18 — TransCLIP on SO400M

User reported approximately **94%** competition accuracy for SO400M (exact score/rank unspecified). Preserve this inductive baseline. Apply the official TransCLIP zero-shot update equations to its cached normalized image features and text prototypes, with fixed upstream defaults; no hyperparameter search and no image re-encoding. Validation and test are adapted separately. Validation labels are used only after inference to measure accuracy. Test labels are never accessed; class count comes from the ten text prototypes. The method explicitly uses unlabeled target images jointly; the supplied starter does not expressly prohibit this, but full competition-specific transduction restrictions have not been independently verified. Confirm eligibility before uploading if additional rules apply.

Implementation/provenance/license: `third_party/transclip/README.md`. Exact chunked neighbor search avoids allocating a full 51,077-square similarity matrix (~10.4 GB float32). Similarities use MPS; sparse updates use CPU. Output: `runs/siglip2-so400m-transclip/submission.csv`. No performance gain is assumed in advance.

### Completed siglip2-so400m-transclip

Validation accuracy: **98.35%**. Runtime: 0.3 minutes. Verified 51,077 predictions in `runs/siglip2-so400m-transclip/submission.csv`. Competition score pending; no target-domain improvement is claimed.

TransCLIP changed 5.01% of the baseline test predictions. Clean validation changed from 97.75% to 98.35%; this is not a competition score. The original 94% submission is preserved.

### TransCLIP competition feedback

User-reported competition accuracy: **92.9%**, approximately **1.1 percentage points below** the SO400M zero-shot baseline (~94%). Clean validation improved from 97.75% to 98.35%, but target performance regressed. Keep the original SO400M submission as the best reported baseline. Do not select this TransCLIP configuration based on its higher clean validation accuracy. The cause is not isolated: incorrect neighborhood propagation, feature-distribution assumptions, and the fixed score scaling are hypotheses, not established explanations. No further adaptation or hyperparameter sweep was launched in response.

## PE-Core cluster competition result

The user reported **95.38%** competition accuracy for the PE-Core-L/14 336px zero-shot submission from Slurm job `1111470` (P100). This is the best reported result so far, approximately **1.38 percentage points above** the rounded SO400M baseline (~94%) and **2.48 points above** SO400M + TransCLIP (92.9%). The submitted command used checkpoint `meta` and the fixed five-template ensemble. Cluster validation metrics, exact runtime, source revision and submission checksum have not been retrieved; these should be imported from the cluster run artifacts rather than inferred. No new experiment was launched in response.

## Prepared PE-Core + SO400M ensemble

Fixed 50/50 blend of saved cosine scores. For each model, subtract each image's mean class score, then divide by the RMS of centered scores measured on the validation split (without using labels). Freeze those scales for test inference. This removes arbitrary model score scale while retaining relative image-to-image margins. It is a heuristic score normalization, not probability calibration. Weights are fixed before evaluating the ensemble; no leaderboard weight sweep is planned. Labels are used only to report validation accuracy. ID sets and validation labels must agree after alignment.

The PE-Core hard-label submission is available locally, but its validation/test score archives still need transferring from the cluster. No ensemble submission or improvement is claimed yet. Run after transfer:

```bash
python ensemble.py --pe runs/pe-core-l14-1111470
python scripts/finish_zero_shot_run.py runs/pe-siglip-ensemble
python scripts/summarize.py
```

Output: `runs/pe-siglip-ensemble/submission.csv`. Keep the standalone PE-Core 95.38% submission as the current best baseline.

### Completed pe-siglip-ensemble

Validation accuracy: **99.08%**. Runtime: 0.0 minutes. Verified 51,077 predictions in `runs/pe-siglip-ensemble/submission.csv`. Competition score pending; no target-domain improvement is claimed.

### Ensemble evaluation and transfer verification

Transferred PE-Core score archives were aligned by ID, and their test argmax predictions exactly match the previously supplied PE-Core submission CSV. Full validation: PE-Core **98.89%**, SO400M **97.75%**, fixed 50/50 normalized ensemble **99.08%**. Models disagree on **5.9949%** of test images; the ensemble changes **2.6509%** of PE predictions. This source-validation improvement is not a competition improvement claim. Verified all 51,077 submission rows. Kaggle score pending. No weights were tuned after observing these results.

### Ensemble competition result

User-reported accuracy: **95.999%** for the fixed PE-Core + SO400M ensemble. This is the best reported result, **+0.619 percentage points** over PE-Core alone (95.38%), approximately **13.4% relative error reduction**. Rank was not supplied. Preserve this exact submission and the fixed normalization/weights as the current competition baseline.

### Leaderboard context and next-stage research

The user subsequently reported rank **30**, with the leader at approximately **99%**. These are user-reported snapshots, not independently verified leaderboard data. [Next-stage research](../docs/next-stage-research.md) proposes PE-Core-G inference, regularized PE-L projection training, conservative LoRA/WiSE-FT, and a conditional target-domain teacher-student experiment. It distinguishes literature evidence from competition hypotheses and gives provisional P100 allocation budgets. No new training or submission was launched during this review.

## Next-stage implementation: PE-G and PE-L projection pilots

Implemented `pe_stage.py`, P100 preflight/download utility and two Slurm launchers; commands and exact protocol are in [the cluster guide](../docs/cluster-next-stage.md). The giant run is zero-shot; projection pilots use 16 and 500 labeled source examples per class, frozen image/text encoders and bias, an initialization penalty, and a fixed 25% weight update. No clean-validation candidate selection or target fitting is performed. Cache blocks are resumable and keyed by data/source hashes, model, preprocessing, package versions and precision. Local fixture tests check pipeline behavior; no new cluster results or competition improvement are claimed.

### Completed PE-L projection pilots (Slurm 1112653)

The P100 job completed in 1h 11m 42s (Slurm elapsed). All five CSVs were verified locally against the 51,077 sample IDs and their saved score archives.

| PE-L candidate | Clean | Posterized | Blur | Test changes versus same-run frozen PE-L |
|---|---:|---:|---:|---:|
| Frozen reference | 98.88% | 96.1% | 95.9% | 0 |
| 16 per class, 25% update | 98.88% | 96.4% | 95.4% | 259 |
| 500 per class, 25% update | 98.95% | 96.3% | 96.1% | 98 |
| 16 per class, full update | 98.68% | 96.3% | 95.0% | 935 |
| 500 per class, full update | 98.94% | 96.6% | 96.2% | 331 |

Each shift diagnostic uses 1,000 CIFAR validation images. The fixed 25% update on 500 examples per class changes 0.19% of test predictions compared with the frozen reference. Competition accuracy remains unknown. The PE-G artifacts were not available locally for this comparison.

The user reported **95.484%** on Kaggle for the 500-per-class, 25% update CSV. It scored **+0.104 percentage points** versus the earlier standalone PE-L submission (95.38%) and **−0.515 points** versus the best PE-L + SigLIP blend (95.999%). The original PE-L used a different inference path, so the standalone comparison does not isolate the effect of the projection update. The frozen reference from this job has no reported competition score.

### Next experiment after the projection result

The [routed verifier research note](../docs/routed-verifier-research.md) records a CPU analysis of existing scores. The lowest-margin 500 clean validation examples contained 78 of the current ensemble's 92 errors. The top three contained the true class in 76 of those 78 cases. The same margin threshold routes 6,572 unlabeled synthetic images. The next proposed method is an open Qwen3-VL verifier on that subset, with a horizontal-flip control and a net corrections gate on held-out diagnostics. No new checkpoint inference was run for this review.

### Completed PE-Core-G zero-shot inference (Slurm 1112660)

PE-G reached **99.40% clean validation accuracy** and a user-reported **96.632% competition accuracy**. This is 1.252 percentage points above standalone PE-L and 0.633 points above the previous best, the PE-L + SigLIP ensemble. Runtime was 637.5 minutes in the P100 runner. The transferred CSV was verified against the saved scores and all 51,077 sample IDs.

### Completed pe-giant-siglip-1112660

Reused the PE-G and SigLIP 2 SO400M score archives. Fixed 50/50 weighting with centered scores and per-model RMS normalization from clean validation, using the same protocol as the PE-L ensemble. Clean validation was **99.40%** for both standalone PE-G and the blend. The blend fixes 25 clean predictions and introduces 25 errors. It changes 944 of 51,077 synthetic predictions (1.85%) relative to PE-G. Verified `runs/pe-giant-siglip-1112660/submission.csv` against its scores and the sample submission.

The user reported **96.874% on Kaggle**, a new best. The blend gains 0.242 percentage points over PE-G alone and 0.875 points over the older PE-L + SigLIP ensemble. Recomputing the verifier diagnostic for this baseline puts 56 of 60 clean errors among the 500 lowest-margin cases and routes 6,234 synthetic test images at the same score threshold.

### Final-day PE-G + SigLIP + PE-L blend

Reused cached scores with fixed weights: 42.5% PE-G, 42.5% SigLIP 2 SO400M, and 15% frozen PE-L. Centered scores and validation RMS normalization match the previous blend protocol. Clean validation went from **99.40% to 99.46%** (10 fixes and 4 new errors), and 256 of 51,077 test predictions changed. The candidate CSV was verified against the full ID list and its score archive. The user reported a new best Kaggle score of **96.926%**, up 0.052 percentage points from the previous best.

### SigLIP 2 Giant checkpoint comparison

With about 13 hours remaining at the time of planning, replace SO400M with SigLIP 2 g-opt/16 at 256px. Reuse both PE archives and the same fixed 42.5/42.5/15 weighting. The [Slurm job](../scripts/siglip_giant.slurm) produces standalone SigLIP and the single planned three-model candidate. This compares checkpoints with native preprocessing. [SigLIP 2 model card](https://huggingface.co/timm/ViT-gopt-16-SigLIP2-256)

Slurm job `1114658` completed. The user-supplied log shows 51,077 test images at 11.9 images/s, **98.78% clean validation** for SigLIP 2 Giant alone, and **99.46% clean validation** for the three-model blend. Compared with the SO400M blend, the Giant blend fixes 15 clean validation predictions, introduces 15 errors, and changes 710 test predictions. The transferred CSV at `runs/pe-giant-siglip-giant-pel-1114658/submission.csv` matches the saved scores and all 51,077 sample IDs.

User-reported Kaggle accuracy: **96.952%**, up 0.026 percentage points from the 96.926% SO400M blend. This is the highest reported score in the experiment log.
