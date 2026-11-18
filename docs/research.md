# Research and experiment priorities

**Latest review:** [Next-stage research after 95.999%](next-stage-research.md) supersedes the initial priorities below and covers PE-Core, efficient fine-tuning, target adaptation, and the actual P100 hardware. The following is the historical starting plan.

Reviewed 2026-11-17. There is no established public SOTA for this private synthetic test set. Results on ImageNet shifts or CIFAR-10-C motivate hypotheses; they do not establish a ranking here. Clean validation is source-domain accuracy, not an estimate of synthetic-domain accuracy.

| Priority | Approach | Why test it | Compute and status |
|---|---|---|---|
| 0 | ImageNet ResNet-18 frozen ridge probe | Cheap pipeline/control baseline | Implemented; CPU subset experiment |
| 1 | DINOv2 ViT-S/14 frozen features + ridge probe | Strong reusable visual features, only a small classifier is fitted | Implemented with timm; T4-friendly at 224px |
| 1 | OpenCLIP ViT-B/32 zero-shot, photo versus mixed-style prompts | Retains broad pretraining knowledge; no supervised adaptation to CIFAR | Implemented; one validation/test inference pass |
| 2 | OpenCLIP frozen ridge probe | Isolate the benefit/cost of CIFAR supervision on the same backbone | Implemented; reuses cached features |
| 2 | DINOv3 small/base and SigLIP 2 base | Newer strong pretrained representations worth comparing | Planned; verify checkpoint access/license and model-specific preprocessing first |
| 3 | LP-FT and WiSE-FT | Fine-tuning can distort features; initialize from a probe and preserve the original model | Planned; short T4 runs, start with low backbone LR |
| 3 | ResNet-18 + AugMix | A useful from-scratch robustness control without external pretraining | Training augmentation implemented; no JSD loss, not a full paper reproduction |
| 4 | Independent-seed predictions / model soups | Reduce variance and combine complementary models | Planned after single-model evidence; soups require identical initialization/architecture |
| 5 | Test-time adaptation / synthetic-data augmentation | Potential gains but adaptation can amplify errors on unknown shifts | Deferred; needs a clear protocol and more validation evidence |

## Primary sources

- [DINOv2 paper](https://arxiv.org/abs/2304.07193) and [official implementation](https://github.com/facebookresearch/dinov2). Frozen features are the first useful experiment; pretraining from scratch is unnecessary. [Selected timm checkpoint](https://huggingface.co/timm/vit_small_patch14_dinov2.lvd142m) uses LVD-142M, Apache-2.0; its default resolution is 518. We explicitly use 224 for cost, which must be recorded when comparing results.
- [OpenCLIP implementation and pretrained model list](https://github.com/mlfoundations/open_clip). Initial model: `ViT-B-32`, `laion2b_s34b_b79k` (LAION-2B). Use the checkpoint's supplied transform and tokenizer. Compare a photo template against the fixed five-template ensemble; avoid tuning prompts to individual test images.
- [DINOv3 paper](https://arxiv.org/abs/2508.10104), [official code/checkpoint access](https://github.com/facebookresearch/dinov3). Newer self-supervised backbones are promising, but are not demonstrated winners on this competition. Check the model-specific license and access terms; weights may require access approval.
- [SigLIP 2 paper](https://arxiv.org/abs/2502.14786). Improved zero-shot and transfer performance across model scales motivates a base-size trial. Not implemented or measured in this repository yet.
- [Fine-Tuning can Distort Pretrained Features (LP-FT)](https://arxiv.org/abs/2202.10054). Provides evidence that better in-distribution fine-tuning accuracy can coexist with worse OOD accuracy. Supports starting with frozen features.
- [Robust fine-tuning of zero-shot models (WiSE-FT)](https://arxiv.org/abs/2109.01903). Interpolate compatible original and fine-tuned **weights**, including aligned heads. Averaging ridge and zero-shot prediction scores is not WiSE-FT. Preserve and report both endpoints; do not choose interpolation solely by clean accuracy.
- [AugMix](https://arxiv.org/abs/1912.02781). Targets corruption robustness. Synthetic rendition shift is different, so improvements are a hypothesis. The optional torchvision augmentation here omits the paper's consistency loss.

## Evaluation protocol

1. Keep the supplied train/validation split. Fit preprocessing statistics and classifier parameters on train only. Ridge regularization is selected using validation; report that selection and avoid treating the selected accuracy as an unbiased independent estimate.
2. Compare methods on identical subset indices first, then rerun promising candidates on full splits. Subset results are explicitly marked; a 2,000-example probe is not a full CIFAR benchmark.
3. Report clean accuracy, per-class accuracy, and confusion matrix. Optional fixed grayscale/posterize/blur/contrast transformations are sensitivity diagnostics only: neither CIFAR-10-C nor a target-domain validation set. They are not used to select ridge alpha.
4. Keep test unlabeled. Do not reconstruct, annotate, or search for hidden test labels. Do not impose a class-balance prior on test predictions. Test images are used only for inference by these scripts.
5. Save score arrays, IDs, exact pretrained identifier, transforms, source snapshot, seed, software versions, data checksums, and elapsed time. Record actual Kaggle scores manually with submission/run ID and date; never substitute clean validation for a test score.
6. Confirm finalists across seeds 42, 43, 44. Feature extraction is deterministic in evaluation mode aside from backend numerical variation; seeds affect subset selection and supervised training. A fixed seed does not promise bitwise GPU reproducibility.

## T4-first compute plan

Start with one T4 (typically 16 GB) and batch size 64 for frozen encoders at 224px. Reduce to 32/16 on OOM. Use a 2,000-image pilot and its measured throughput to estimate the full run; do not assume hardware-independent runtimes. Full ridge runs encode 60,000 source images, plus 51,077 test images if `--submit`; four full proxy evaluations add 40,000 forward passes. Store features once and reuse them across regularization choices. The feature cache uses normalized float32 arrays; 50,000 x 768 requires roughly 154 MB before filesystem overhead.

Next spend budget on DINOv2-S versus CLIP-B comparisons, then DINOv3/SigLIP 2, then short LP-FT/WiSE-FT runs if warranted. Avoid giant backbones, diffusion generation, and foundation-model pretraining initially. Multiple GPUs are more useful for independent experiments than distributed training at this scale. The included Slurm template is optional and must be adapted to the actual scheduler/partition.
