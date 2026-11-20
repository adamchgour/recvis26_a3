# Next experiment after PE-L projection adaptation

**Update, 2026-11-20.** The best reported submission is now the fixed PE-G + SigLIP 2 SO400M blend at **96.874%**. Using this blend's clean fifth-percentile score margin (0.857399), the lowest-margin 500 validation examples contain 56 of the 60 clean errors. The true class is in the top three for 50 of those 56. This threshold routes 6,234 of 51,077 synthetic images (12.2%). Use the new blend as the verifier baseline. The older PE-L statistics below are retained for comparison.

Reviewed 2026-11-19. The best reported Kaggle score is **95.999%** from PE-L + SigLIP 2 SO400M. The PE-L projection pilot scored **95.484%**. It changed only 98 of 51,077 test predictions relative to the frozen PE-L from the same run. The PE-G test scores have yet to be imported. Keep PE-G standalone versus the fixed PE-G + SO400M blend as the pending encoder comparison.

## Recommendation

Pilot **Qwen3-VL-4B-Instruct as a verifier for low-margin predictions** from the best ensemble. Resize the 32px full image for the verifier's processor and ask it to choose among three candidate classes. Leave the base prediction in place unless the verifier provides a consistent alternative. This adds a model that can weigh visual evidence conditioned on the candidates with no additional training.

The [G2D preprint](https://arxiv.org/html/2608.26744v1) gives a concrete precedent for routing ambiguous predictions to a generative verifier. Its main table reports 68.85% average across eight datasets, compared with 59.35% for CLIP ViT-B/16 and 63.11% for standalone Qwen3-VL-8B. The benchmarks, weaker retrieval model, and 8B verifier differ from our setting. Its published gains do not estimate our result. The [Qwen3-VL-4B-Instruct checkpoint](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) is Apache 2.0 and runs locally. A batch-size-one FP16 pilot can test the 16 GB P100 without relying on BF16 or FlashAttention. Report memory and throughput before reserving a full job.

## What the saved scores show

The following diagnostic used the saved PE-L + SO400M scores with no new image passes. Define margin as the difference between the highest and second-highest normalized ensemble scores. The threshold is the clean-validation fifth percentile (approximately 0.776883 in this run's score units).

| Quantity | Count |
|---|---:|
| Incorrect clean-validation predictions | 92 of 10,000 |
| Clean cases routed at this threshold | 500 |
| Incorrect clean predictions among the 500 | 78 |
| Routed errors with the true class in the top two | 66 of 78 |
| Routed errors with the true class in the top three | 76 of 78 |
| Unlabeled synthetic images meeting the same threshold | 6,572 of 51,077 |
| Synthetic images on which PE-L and SO400M disagree | 3,062 of 51,077 |

The base ensemble is already correct on 422 of the 500 routed clean images (84.4%). A verifier must correct more errors than it introduces. Restricting the candidates to the top three preserves the correct label for 76 of 78 routed errors. A perfect choice among those three with zero incorrect overrides would add at most 0.76 percentage points on this clean diagnostic. Synthetic routing coverage measures work required, and gives no estimate of the number of synthetic errors.

Forced overrides with existing model scores did not help among these same 500 clean images. Each alternate model selected its highest-scored class from the ensemble's top three. PE-L fixed 22 and broke 41. The adapted PE-L fixed 25 and broke 38. DINOv2-S ridge fixed 52 and broke 73. This is a practical reason to test a different verifier and to allow abstention. The diagnostic threshold describes this particular score archive. Recompute or validate the gate if switching to PE-G.

## Pilot design

1. Compare the unchanged ensemble, a single horizontal flip averaged with the original scores for routed images, and restricted Qwen scoring on a fixed labeled validation protocol. Use clean and prespecified shifted views. Make separate comparisons on the same examples. Keep a labeled evaluation split separate from any selection of margin and override thresholds. The [CVPR 2024 ZERO paper](https://openaccess.thecvf.com/content/CVPR2024/html/Zanella_On_the_Test-Time_Zero-Shot_Generalization_of_Vision-Language_Models_Do_We_CVPR_2024_paper.html) motivates a frozen multiview control. The proposed single-flip comparison is simpler than ZERO.
2. Pass the full image and three class names in a neutral prompt. Score only three allowed option tokens. Check the tokenizer's option encoding and use a fixed reordered second presentation to detect position bias. Keep the original prediction when the two orders disagree or the requested override falls below the chosen verifier margin. Evaluate this as a G2D-inspired protocol. The paper uses a different gate and normally supplies discriminative probabilities in the prompt.
3. Record correct-to-wrong and wrong-to-correct counts, net accuracy change, coverage, and per-class effects. Advance to synthetic inference only when the verifier produces net improvements on held-out shifted diagnostics and compares favorably with the cheap flip control. Those diagnostics still cannot establish Kaggle accuracy.
4. Time 100–200 representative GPU examples and track peak allocated memory. At 6,572 routed images, one image per second across both prompt orders would imply about 1h 50m plus checkpoint loading. Actual time scales with the measured gate coverage and effective two-order throughput. Only images passing the fixed gate receive verifier inference. No cross-image propagation or model updates are part of inference.

## Alternative model and inexpensive prompt control

- **SigLIP 2 g-opt/16 at 256px** is the next straightforward full zero-shot encoder. Table 1 reports 84.5% on ImageNet for this checkpoint, versus 83.2% for the current SO400M/14 at 224px and 85.0% for g-opt at 384px. The 256px version uses 256 image tokens versus 576 at 384px and favors an initial P100 trial. The PE paper's ObjectNet results also show the 384px SigLIP giant performing close to PE-G. Compare giant SigLIP standalone and as a replacement for SO400M in the fixed blend. Use the provided checkpoint preprocessing. [SigLIP 2 paper](https://arxiv.org/html/2502.14786v1#S3), [256px checkpoint](https://huggingface.co/google/siglip2-giant-opt-patch16-256), [PE paper](https://arxiv.org/html/2504.13181v1).
- **Fixed class synonyms and subtype prompts** can reuse cached image embeddings. Adapt the idea from CuPL and CHiLS by adding a small equal-sized set of ordinary names and visual descriptions per class, with the existing five prompts as a control. This has low inference cost where image features are already cached. WaffleCLIP shows that prompt diversity itself can explain some reported descriptor gains, so compare one preset rather than assuming more detailed descriptors win. [CuPL](https://openaccess.thecvf.com/content/ICCV2023/html/Pratt_What_Does_a_Platypus_Look_Like_Generating_Customized_Prompts_for_ICCV_2023_paper.html), [CHiLS](https://proceedings.mlr.press/v202/novack23a.html), [WaffleCLIP](https://openaccess.thecvf.com/content/ICCV2023/html/Roth_Waffling_Around_for_Performance_Visual_Classification_with_Random_Words_and_ICCV_2023_paper.html).

Defer further source-only fine-tuning and another TransCLIP sweep until a method can demonstrate improved accuracy on a more relevant validation proxy. The [CLIP robustness study](https://arxiv.org/html/2410.01534v2) gives additional evidence that common cross-entropy fine-tuning can weaken shape bias, while contrastive fine-tuning preserves more of it in their setup. That supports the order of experiments and does not rule out FLYP on matched training data.
