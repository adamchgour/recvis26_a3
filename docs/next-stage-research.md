# Next stage: beyond 95.999% synthetic accuracy

Research review: 2026-11-18. This is an experiment proposal, not a report of new training. No cluster job was launched. User reports rank 30 and a leader at approximately 99%; the leaderboard and winning approach have not been independently inspected.

## Evidence from this project

| Method | Clean validation | User-reported competition |
|---|---:|---:|
| DINOv2-S frozen ridge | 96.79% | ~79% |
| ResNet18 from scratch, 20 epochs | 91.11% | ~45% |
| SigLIP 2 SO400M zero-shot | 97.75% | ~94% |
| SO400M + TransCLIP | 98.35% | 92.9% |
| PE-Core-L zero-shot | 98.89% | 95.38% |
| Fixed PE-Core-L + SO400M ensemble | 99.08% | 95.999% |

The ensemble removes 13.4% of PE-L's errors. Reaching 99% from 95.999% would require removing roughly 75% of the remaining errors on the same evaluation population. This is a substantial gap, not evidence of a particular winning technique. Stronger pretrained encoders and model diversity have helped; source-domain fitting and transduction have not yet demonstrated a benefit. The ResNet result concerns a bounded, from-scratch recipe, not all CNNs or pretrained fine-tuning.

Clean validation is already above 99%. Selecting another method because it improves that number alone would repeat the TransCLIP mistake. PE and SO400M disagree on 5.995% of test images, but agreement does not establish correctness: both can share a systematic mistake.

## Prioritized experiments

### 1. Stronger zero-shot teacher: PE-Core-G/14-448

[Meta's official table](https://github.com/facebookresearch/perception_models) reports G versus L at 85.4 versus 83.5 ImageNet accuracy, 92.6 versus 89.0 ImageNet-A, and 88.2 versus 84.7 ObjectNet. This supports testing G; it does not predict its score here. First evaluate G alone with the same five prompts and checkpoint-native preprocessing. Then prepare one fixed ensemble with SO400M using the existing normalization protocol. Retain all individual scores.

Alternative: [SigLIP 2 g-opt/16-384](https://google-research.github.io/big_vision/big_vision/configs/proj/image_text/README_siglip2.html), potentially useful because the SigLIP family already adds complementary predictions. Do not automatically include every old, weaker model in the ensemble. Changing size and resolution together is a checkpoint comparison, not an isolated scaling experiment.

On P100 16 GB, giant-model inference needs a small-batch memory test; process text embeddings first and release the text tower where supported. FP16 weights alone do not establish that activations fit. Prefer a 24–48 GB or larger GPU for this route if available. No giant-model training on the first round.

### 2. Low-cost supervised adaptation: regularized visual projection

[ProLIP, WACV 2026](https://arxiv.org/abs/2410.05270), [official code](https://github.com/astra-vision/ProLIP), updates the final visual projection while penalizing drift from its pretrained weights. Its few-shot evidence motivates a small experiment; it does not validate full-CIFAR training on PE under this particular shift.

Freeze PE-L's image backbone and text tower, retain the ten text prototypes, and train only its compatible final projection with cross-entropy plus distance-to-initialization regularization. Confirm the exact PE projection implementation first. Cache features **before** the trained projection; our normalized final embeddings cannot replace those features for an exact implementation. A residual adapter on existing embeddings would be a different method and must be named accordingly.

Use a fixed 16-shot-per-class pilot and a larger source-data control rather than blindly extrapolating the paper's shot-dependent penalty to 5,000 examples per class. Preserve the untouched endpoint. This is a cheap test of whether source supervision can improve the class boundary without discarding the broad visual representation. It may still worsen synthetic accuracy.

### 3. Backbone adaptation: PE-L LoRA with preservation of the original model

[CLIP-LoRA](https://openaccess.thecvf.com/content/CVPR2024W/PV/html/Zanella_Low-Rank_Few-Shot_Adaptation_of_Vision-Language_Models_CVPRW_2024_paper.html) motivates efficient adaptation, but fewer trainable parameters are not a guarantee of robustness or negligible activation memory.

Proposed pilot: freeze the text tower; put rank-4 or rank-8 LoRA in the last four visual transformer blocks; train 1–3 epochs with conservative learning rate, mild crop/flip augmentation, and a penalty for departing from the original model's predictions. Freeze the early image blocks so their forward pass needs no backward graph. Use native resolution initially. This combined recipe is our hypothesis, not a reproduction of CLIP-LoRA.

[WiSE-FT](https://arxiv.org/abs/2109.01903) supports interpolating original and adapted compatible weights to preserve robustness. For LoRA, scale the merged weight delta; an initial fixed alpha of 0.25 gives a conservative candidate. Evaluate alpha 0 and 1 as endpoints, and distinguish weight interpolation from our existing score ensemble. Do not select a large interpolation sweep on the public leaderboard.

[FLYP](https://arxiv.org/abs/2212.00638), [code](https://github.com/locuslab/FLYP), retains image-text contrastive training rather than replacing it with ordinary classifier training. It reports improved out-of-distribution transfer, so it is a worthwhile later comparator on PE-L if memory permits. Faithful FLYP trains both towers; visual-only LoRA with a frozen text classifier is not FLYP. Small microbatches and duplicated class prompts require care: gradient accumulation alone does not create a larger contrastive-negative pool. SigLIP's sigmoid pretraining objective is different from CLIP's contrastive softmax, so do not transfer the loss blindly between families.

### 4. Higher-upside, higher-risk: learn from the unlabeled synthetic distribution

If competition rules permit training on unlabeled test images, a teacher-student experiment directly addresses the missing domain. [LaFTer](https://papers.neurips.cc/paper_files/paper/2023/hash/123a18dfd821c8b440f42a00a27648d6-Abstract-Conference.html) establishes label-free VLM adaptation as a research direction. Our proposed ensemble-teacher variant would not be a LaFTer reproduction and needs no proprietary language-model service.

Use frozen PE/SigLIP teacher predictions. Initially accept only examples with teacher agreement and stable predictions across mild views; use soft targets and retain labeled source batches. Train a small adapter or last-block LoRA for one short round with teacher-preservation regularization. Log acceptance and prediction counts by class without imposing uniform test class frequencies. Cosine-score softmax confidence is not automatically calibrated; fix a temperature protocol using source data and report its target limitations.

Keep a disjoint unlabeled monitoring subset for stability diagnostics, but do not describe it as an accuracy validation set. Confidence growth or agreement growth cannot establish correctness. Disagreement examples should not receive hard pseudo-labels in the first round. This can reinforce shared teacher errors; the TransCLIP regression is a concrete reason to retain the frozen teacher and avoid iterative self-training initially. Full competition-specific transduction rules remain unverified.

## Evaluation before spending more GPU time

- Audit the current prompt and preprocessing path. Compare the fixed five-template baseline with photo-only and a small predetermined class-synonym set using cached image features. Do not hand-adjust predictions or prompts for individual test images. Mild full-image/flip averaging is a separate ablation; aggressive crops of 32px inputs can remove the object.
- Keep clean validation as a regression check. Add fixed style/corruption diagnostics and, where label mapping is defensible, an independently labeled external rendition dataset. External subsets need documented class mapping, provenance, overlap checks, and separate reporting; they are proxies, not synthetic-test accuracy estimates.
- For checkpoints, report clean and proxy accuracy, per-class performance, prediction drift, elapsed time, peak GPU memory, and exact data usage. Reuse one fixed selection protocol and preserve original zero-shot outputs.
- Predeclare a small set of candidates and spend scarce leaderboard submissions on distinct hypotheses. Freeze a final choice rather than repeatedly optimizing public score. No hidden-label reconstruction, manual test annotation, or assumptions about test class balance.

## Compute budget and decision gates

Actual available hardware is a Tesla P100 16 GB; the working environment is PyTorch 2.5.1 + CUDA 12.1 with sm_60 support. Do not assume BF16, FlashAttention, or current-wheel compatibility. Use the known working environment, FP16/FP32 as appropriate, and measure peak memory.

These are provisional **allocation budgets**, not measured runtimes; exclude scheduler wait and downloads:

| Experiment | Initial P100 allocation | Gate |
|---|---:|---|
| Cached prompt/score ablations | Minutes; no image backbone pass | Exact ID and transform checks |
| PE-L pre-projection extraction + projector pilot | 2–4 GPU-hours | Throughput and equivalent frozen predictions first |
| PE-L last-block LoRA, 1–3 epochs | 6–12 GPU-hours | 100–200 training steps establish memory/ETA |
| PE-G inference on validation + 51,077 test images | Reserve 6–12 GPU-hours initially | Small-batch fit and 1,000-image timing; may need longer or a larger GPU |
| One target pseudo-label adaptation round | 6–12 GPU-hours, plus any new teacher views | Eligibility and stable teacher first |

Estimate runtime from measured images/second, dataset size, epochs, validation passes, and a modest overhead allowance. The earlier cluster progress snapshot included startup and is not a completed PE-L runtime benchmark. Several P100s are initially more useful for independent experiments than complex distributed giant-model fine-tuning.

## Approaches to defer

- Another from-scratch ResNet/AlexNet: does not exploit the representation that already transfers well.
- Full giant-model fine-tuning: poor first use of 16 GB GPUs and substantial forgetting risk.
- Blind entropy minimization / more TransCLIP sweeps: confidence or clean accuracy can increase while target accuracy falls.
- Diffusion-generated training data: plausible if styles match, but generation, filtering and label fidelity add confounders; first establish that modest adaptation helps.
- [TuneCLIP (2026)](https://arxiv.org/abs/2601.09859): relevant modern post-pretraining work, but its reported setup uses DFN subsets with 12M/60M image-text pairs and eight-GPU training. It is not a drop-in cheap adaptation of our 50k labeled images.

Recommended first round: PE-G zero-shot as the stronger teacher comparison, plus a PE-L projection pilot. Advance to regularized last-block LoRA if the evaluation supports adaptation. Target-aware teacher-student training is the more ambitious follow-up, not a promised route to 99%.
