# Research Log – AI Lab I-II

## Project
Constraint-Aware Emotion Detection (GoEmotions)

---

## Experiment 0 – DistilBERT single-label smoke test

**Date:** 2026-04-01

### Goal
Verify that the Hugging Face training pipeline works end-to-end on a simplified single-label setup.

### Setup
- Dataset: GoEmotions (simplified)
- Filtering: only single-label samples
- Model: distilbert-base-uncased
- Task: single-label classification
- Train size: 1000
- Validation size: 200
- Epochs: 1
- Batch size: 16

### Metrics
- Accuracy
- Macro-F1

### Results
- Accuracy: not recorded
- Macro-F1: not recorded

### Observations
- The training and evaluation pipeline ran successfully end-to-end.
- The setup was useful as an initial sanity check for tokenization, model loading, training, and evaluation.
- This experiment was intentionally simplified and does not match the final research setting.

### Conclusion
This experiment served as a sanity check only. The setup is not aligned with the final multi-label research task.

---

## Experiment 1 – DistilBERT multi-label baseline (initial run)

**Date:** 2026-04-03

### Goal
Establish the first multi-label baseline aligned with the main research objective.

### Setup
- Dataset: GoEmotions (full 28-label multi-label version)
- Model: distilbert-base-uncased
- Task: multi-label classification
- Label encoding: multi-hot vectors
- Loss: BCEWithLogitsLoss
- Output interpretation: sigmoid + fixed threshold 0.5
- Tail labels:
  - grief (16)
  - pride (21)
  - relief (23)
  - nervousness (19)
  - embarrassment (12)
  - remorse (24)
  - fear (14)
  - desire (8)
- Train size: 2000
- Validation size: 500
- Epochs: 1
- Batch size: 16

### Metrics
- Micro-F1
- Macro-F1
- Tail Recall

### Results
- Micro-F1: 0.0
- Macro-F1: 0.0
- Tail Recall: 0.0
- Training loss: 0.17172127962112427
- Eval loss: 0.2711769943237305
- Max predicted probability on validation set: 0.33828905
- Mean predicted probability on validation set: 0.07850569

### Observations
- The multi-label training and evaluation pipeline ran successfully end-to-end.
- Training loss decreased during training, suggesting that optimization itself was functioning.
- The all-zero classification metrics were caused by the fixed threshold of 0.5, not by an implementation bug.
- Validation probabilities remained well below 0.5 after 1 epoch on the small subset.
- This indicates that the default threshold is too strict for this early baseline setting.

### Conclusion
This is the first successful end-to-end multi-label baseline run. The result shows that fixed thresholding at 0.5 is unsuitable in this setting, and threshold selection is likely to be a critical part of the research problem.

---

## Experiment 2 – Threshold sweep on initial multi-label baseline

**Date:** 2026-04-03

### Goal
Test how sensitive the initial multi-label baseline is to threshold selection, especially with respect to tail-label recall.

### Setup
- Same trained model as in Experiment 1
- No retraining
- Validation set: 500 samples
- Thresholds tested: 0.05, 0.10, 0.15, 0.20, 0.25, 0.30

### Metrics
- Micro-F1
- Macro-F1
- Tail Recall

### Results
- Threshold 0.05:
  - Micro-F1: 0.0881
  - Macro-F1: 0.0713
  - Tail Recall: 0.8750
- Threshold 0.10:
  - Micro-F1: 0.1929
  - Macro-F1: 0.0247
  - Tail Recall: 0.0000
- Threshold 0.15:
  - Micro-F1: 0.2844
  - Macro-F1: 0.0171
  - Tail Recall: 0.0000
- Threshold 0.20:
  - Micro-F1: 0.2844
  - Macro-F1: 0.0171
  - Tail Recall: 0.0000
- Threshold 0.25:
  - Micro-F1: 0.2844
  - Macro-F1: 0.0171
  - Tail Recall: 0.0000
- Threshold 0.30:
  - Micro-F1: 0.2844
  - Macro-F1: 0.0171
  - Tail Recall: 0.0000

### Observations
- Threshold selection has a very strong effect on the resulting metrics.
- A very low threshold (0.05) dramatically improves tail recall.
- However, this comes with lower Micro-F1.
- For thresholds 0.10 and above, tail recall collapses to 0.0.
- This suggests that rare-label detection is highly sensitive to decision thresholding in the current baseline setting.

### Conclusion
Thresholding is not a minor implementation detail in this task, but a central part of model behavior. In this initial baseline, lower thresholds recover rare-label recall, while higher thresholds favor overall Micro-F1 at the cost of missing tail labels completely.

---

## Experiment 3 – Fine-grained threshold sweep

**Date:** 2026-04-03

### Goal
Identify a more precise threshold region where tail recall can be preserved while improving overall performance.

### Setup
- Same trained model as previous experiments
- No retraining
- Thresholds tested: 0.05–0.10 (step 0.01)

### Results
- Threshold 0.05:
  - Micro-F1: 0.0881
  - Macro-F1: 0.0713
  - Tail Recall: 0.8750
- Threshold 0.06:
  - Micro-F1: 0.0964
  - Macro-F1: 0.0652
  - Tail Recall: 0.5000
- Threshold 0.07:
  - Micro-F1: 0.1279
  - Macro-F1: 0.0572
  - Tail Recall: 0.0000
- Threshold 0.08:
  - Micro-F1: 0.1584
  - Macro-F1: 0.0450
  - Tail Recall: 0.0000
- Threshold 0.09:
  - Micro-F1: 0.1836
  - Macro-F1: 0.0342
  - Tail Recall: 0.0000
- Threshold 0.10:
  - Micro-F1: 0.1929
  - Macro-F1: 0.0247
  - Tail Recall: 0.0000

### Observations
- Tail recall exhibits a sharp drop between thresholds 0.06 and 0.07.
- Even a small increase in threshold can completely eliminate detection of rare emotion labels.
- Lower thresholds significantly improve tail recall but reduce Micro-F1.
- The model outputs for tail labels are clustered in a very low probability range.

### Conclusion
The results confirm that threshold selection is a highly sensitive and critical component in multi-label emotion detection. Small threshold changes can drastically affect rare-label performance, suggesting that fixed global thresholds are suboptimal.

---

## Experiment 4 – Per-class thresholding

**Date:** 2026-04-03

### Goal
Test whether assigning different thresholds to tail and non-tail labels improves the trade-off between overall performance and rare-label recall.

### Setup
- Same trained model as previous experiments
- Tail labels: threshold = 0.05
- Non-tail labels: threshold = 0.1

### Results
- Micro-F1: 0.0860
- Macro-F1: 0.0300
- Tail Recall: 0.8750

### Observations
- Tail recall remains high, matching the performance of the global threshold = 0.05 setting.
- However, Micro-F1 does not improve compared to the low global threshold baseline.
- This suggests that non-tail label predictions are also low-confidence, and a threshold of 0.1 is still too strict for many labels.

### Conclusion
Per-class thresholding alone is not sufficient to improve the balance between overall performance and tail recall in this setting. The issue appears to be related to generally low prediction confidence rather than thresholding alone.

---

## Experiment 5 – DistilBERT multi-label baseline (3 epochs)

**Date:** 2026-04-03

### Goal
Test whether longer training improves probability calibration and reduces extreme threshold sensitivity.

### Setup
- Dataset: GoEmotions (full 28-label multi-label version)
- Model: distilbert-base-uncased
- Task: multi-label classification
- Label encoding: multi-hot vectors
- Loss: BCEWithLogitsLoss
- Train size: 2000
- Validation size: 500
- Epochs: 3
- Batch size: 16
- Tail labels:
  - grief (16)
  - pride (21)
  - relief (23)
  - nervousness (19)
  - embarrassment (12)
  - remorse (24)
  - fear (14)
  - desire (8)

### Results
- Eval loss: 0.14661844074726105
- Eval Micro-F1 (threshold = 0.5): 0.0510
- Eval Macro-F1 (threshold = 0.5): 0.0063
- Eval Tail Recall (threshold = 0.5): 0.0000
- Max predicted probability on validation set: 0.527259
- Mean predicted probability on validation set: 0.064281803

### Threshold sweep
- Threshold 0.05:
  - Micro-F1: 0.1826
  - Macro-F1: 0.0737
  - Tail Recall: 0.0000
- Threshold 0.10:
  - Micro-F1: 0.2933
  - Macro-F1: 0.0510
  - Tail Recall: 0.0000
- Threshold 0.15:
  - Micro-F1: 0.3557
  - Macro-F1: 0.0521
  - Tail Recall: 0.0000
- Threshold 0.20:
  - Micro-F1: 0.3519
  - Macro-F1: 0.0503
  - Tail Recall: 0.0000
- Threshold 0.25:
  - Micro-F1: 0.3447
  - Macro-F1: 0.0510
  - Tail Recall: 0.0000
- Threshold 0.30:
  - Micro-F1: 0.3283
  - Macro-F1: 0.0528
  - Tail Recall: 0.0000

### Fine-grained threshold sweep
- Threshold 0.05:
  - Micro-F1: 0.1826
  - Macro-F1: 0.0737
  - Tail Recall: 0.0000
- Threshold 0.06:
  - Micro-F1: 0.2070
  - Macro-F1: 0.0684
  - Tail Recall: 0.0000
- Threshold 0.07:
  - Micro-F1: 0.2450
  - Macro-F1: 0.0608
  - Tail Recall: 0.0000
- Threshold 0.08:
  - Micro-F1: 0.2696
  - Macro-F1: 0.0573
  - Tail Recall: 0.0000
- Threshold 0.09:
  - Micro-F1: 0.2856
  - Macro-F1: 0.0553
  - Tail Recall: 0.0000
- Threshold 0.10:
  - Micro-F1: 0.2933
  - Macro-F1: 0.0510
  - Tail Recall: 0.0000

### Per-class thresholding
- Tail labels: threshold = 0.05
- Non-tail labels: threshold = 0.10
- Micro-F1: 0.2931
- Macro-F1: 0.0510
- Tail Recall: 0.0000

### Observations
- Increasing the number of epochs substantially improved Micro-F1 compared to the 1-epoch run.
- The model now produces higher-confidence outputs overall.
- However, tail recall remains 0.0 across all tested threshold settings.
- This indicates that the current baseline does not learn the rare labels sufficiently.
- Threshold tuning alone is not enough to recover tail-label performance in this setting.

### Conclusion
Longer training improves overall performance but does not solve rare-label detection. The next step should focus on tail-aware learning rather than thresholding alone.

---

## Experiment 6 – Tail label support analysis

### Goal
Verify whether the lack of tail-label performance is due to insufficient data in the sampled subsets.

### Results
Train subset (2000 samples):
- grief: 7
- pride: 3
- relief: 8
- nervousness: 6
- embarrassment: 10
- remorse: 21
- fear: 21
- desire: 26

Validation subset (500 samples):
- grief: 1
- pride: 4
- relief: 1
- nervousness: 2
- embarrassment: 5
- remorse: 13
- fear: 8
- desire: 8

### Observations
- Several tail labels have extremely low support in both training and validation subsets.
- Some labels appear only 1–2 times in validation, making recall highly unstable.

### Conclusion
The current subset size is insufficient for reliable evaluation of tail-label performance.

---

## Experiment 7 – DistilBERT multi-label baseline with larger training subset

**Date:** 2026-04-03

### Goal
Test whether increasing the training subset size improves rare-label learning and reduces the extreme instability observed in earlier runs.

### Setup
- Dataset: GoEmotions (full 28-label multi-label version)
- Model: distilbert-base-uncased
- Task: multi-label classification
- Label encoding: multi-hot vectors
- Loss: BCEWithLogitsLoss
- Train size: 5000
- Validation size: 500
- Epochs: 3
- Batch size: 16
- Tail labels:
  - grief (16)
  - pride (21)
  - relief (23)
  - nervousness (19)
  - embarrassment (12)
  - remorse (24)
  - fear (14)
  - desire (8)

### Eval results at default threshold 0.5
- Eval loss: 0.1073664128780365
- Eval Micro-F1: 0.4208605482717521
- Eval Macro-F1: 0.14515260309074549
- Eval Tail Recall: 0.0
- Max predicted probability on validation set: 0.91006434
- Mean predicted probability on validation set: 0.04407998

### Threshold sweep
- Threshold 0.05:
  - Micro-F1: 0.3533
  - Macro-F1: 0.2657
  - Tail Recall: 0.3029
- Threshold 0.10:
  - Micro-F1: 0.4831
  - Macro-F1: 0.3388
  - Tail Recall: 0.1839
- Threshold 0.15:
  - Micro-F1: 0.5196
  - Macro-F1: 0.3102
  - Tail Recall: 0.0986
- Threshold 0.20:
  - Micro-F1: 0.5348
  - Macro-F1: 0.3106
  - Tail Recall: 0.0986
- Threshold 0.25:
  - Micro-F1: 0.5302
  - Macro-F1: 0.2844
  - Tail Recall: 0.0481
- Threshold 0.30:
  - Micro-F1: 0.5077
  - Macro-F1: 0.2449
  - Tail Recall: 0.0000

### Fine-grained threshold sweep
- Threshold 0.05:
  - Micro-F1: 0.3533
  - Macro-F1: 0.2657
  - Tail Recall: 0.3029
- Threshold 0.06:
  - Micro-F1: 0.3923
  - Macro-F1: 0.2955
  - Tail Recall: 0.2716
- Threshold 0.07:
  - Micro-F1: 0.4266
  - Macro-F1: 0.3189
  - Tail Recall: 0.2620
- Threshold 0.08:
  - Micro-F1: 0.4452
  - Macro-F1: 0.3232
  - Tail Recall: 0.2151
- Threshold 0.09:
  - Micro-F1: 0.4661
  - Macro-F1: 0.3299
  - Tail Recall: 0.1839
- Threshold 0.10:
  - Micro-F1: 0.4831
  - Macro-F1: 0.3388
  - Tail Recall: 0.1839

### Per-class thresholding
- Tail labels: threshold = 0.05
- Non-tail labels: threshold = 0.10
- Micro-F1: 0.4818
- Macro-F1: 0.3373
- Tail Recall: 0.3029

### Tail label support
Train subset (5000 samples):
- grief: 12
- pride: 9
- relief: 18
- nervousness: 23
- embarrassment: 28
- remorse: 69
- fear: 67
- desire: 78

Validation subset (500 samples):
- grief: 1
- pride: 4
- relief: 1
- nervousness: 2
- embarrassment: 5
- remorse: 13
- fear: 8
- desire: 8

### Observations
- Increasing training subset size substantially improved both Micro-F1 and Macro-F1.
- The model now produces much higher-confidence outputs than in earlier runs.
- Tail recall is no longer uniformly zero once lower thresholds are used.
- The results show a clear trade-off between overall performance and rare-label recall.
- Per-class thresholding improves tail recall substantially while preserving relatively strong overall performance.
- Extremely low support for some tail labels in the validation subset still makes tail evaluation noisy.

### Conclusion
The earlier tail-label failure was not solely a thresholding issue, but was strongly affected by insufficient training support. With a larger training subset, thresholding becomes meaningfully effective, and per-class thresholding emerges as a promising strategy for balancing overall performance and rare-label recall.

---

## Experiment 8 – Tail-example oversampling

**Date:** 2026-04-03

### Goal
Test whether oversampling tail-label examples improves rare emotion detection.

### Setup
- Base training subset: 5000 samples
- Tail-containing examples duplicated once (2× frequency)
- Oversampled train size: 5295
- Same model and training setup as Experiment 7

### Eval results at default threshold 0.5
- Eval loss: 0.10371033847332001
- Eval Micro-F1: 0.4400
- Eval Macro-F1: 0.2177
- Eval Tail Recall: 0.1647
- Max predicted probability on validation set: 0.9287127
- Mean predicted probability on validation set: 0.04417675

### Results (threshold sweep)

- Threshold 0.05:
  - Micro-F1: 0.3625
  - Macro-F1: 0.2935
  - Tail Recall: 0.4938

- Threshold 0.10:
  - Micro-F1: 0.4968
  - Macro-F1: 0.3525
  - Tail Recall: 0.2969

- Threshold 0.15:
  - Micro-F1: 0.5375
  - Macro-F1: 0.3632
  - Tail Recall: 0.2812

- Threshold 0.20:
  - Micro-F1: 0.5497
  - Macro-F1: 0.3612
  - Tail Recall: 0.2464

- Threshold 0.25:
  - Micro-F1: 0.5573
  - Macro-F1: 0.3555
  - Tail Recall: 0.2464

- Threshold 0.30:
  - Micro-F1: 0.5470
  - Macro-F1: 0.3346
  - Tail Recall: 0.2464
  
### Observations
- Oversampling significantly improves tail recall across all thresholds.
- Unlike earlier experiments, tail recall remains non-zero even at higher thresholds.
- Overall performance (Micro-F1) also improves slightly.
- This suggests that oversampling improves the learned representation of rare labels, not just threshold sensitivity.

### Conclusion
Oversampling is an effective and simple strategy for improving rare-label detection, outperforming threshold tuning alone.

---

## Experiment 9 – Tail precision / recall / F1 analysis on the 5000-sample baseline

**Date:** 2026-04-03

### Goal
Evaluate whether the improved tail recall at low threshold corresponds to meaningful rare-label detection or only to excessive false positives.

### Setup
- Same trained model as in Experiment 7
- No retraining
- Dataset setting: 5000-sample training subset, no oversampling
- Evaluation threshold: 0.05
- Tail labels:
  - grief (16)
  - pride (21)
  - relief (23)
  - nervousness (19)
  - embarrassment (12)
  - remorse (24)
  - fear (14)
  - desire (8)

### Results
- Tail Precision: 0.2144
- Tail Recall: 0.2873
- Tail F1: 0.1228

### Observations
- Low-threshold prediction improves tail recall, but precision remains limited.
- However, tail precision does not collapse completely, suggesting that the model is learning at least some meaningful signal for rare labels.
- This indicates that the observed tail recall is not purely a threshold artifact.

### Conclusion
The 5000-sample baseline achieves non-trivial tail-label detection at low threshold, but the precision-recall trade-off remains substantial. Further improvement likely requires tail-aware learning beyond threshold selection alone.

---

## Experiment 10 – Class-weighted loss on the 5000-sample training subset

**Date:** 2026-04-10

### Goal
Test whether class-weighted loss improves rare-label detection more effectively than thresholding or oversampling.

### Setup
- Dataset: GoEmotions (full 28-label multi-label version)
- Model: distilbert-base-uncased
- Task: multi-label classification
- Label encoding: multi-hot vectors
- Train size: 5000
- Validation size: 500
- Epochs: 3
- Batch size: 16
- Loss: BCEWithLogitsLoss with class-dependent positive weights
- Tail labels:
  - grief (16)
  - pride (21)
  - relief (23)
  - nervousness (19)
  - embarrassment (12)
  - remorse (24)
  - fear (14)
  - desire (8)

### Eval results at default threshold 0.5
- Eval loss: 0.9538329839706421
- Eval Micro-F1: 0.3719
- Eval Macro-F1: 0.3455
- Eval Tail Recall: 0.7156
- Max predicted probability on validation set: 0.9778
- Mean predicted probability on validation set: 0.2265

### Threshold sweep
- Threshold 0.05:
  - Micro-F1: 0.1014
  - Macro-F1: 0.0884
  - Tail Recall: 0.9688
- Threshold 0.10:
  - Micro-F1: 0.1329
  - Macro-F1: 0.1123
  - Tail Recall: 0.9281
- Threshold 0.15:
  - Micro-F1: 0.1637
  - Macro-F1: 0.1402
  - Tail Recall: 0.8969
- Threshold 0.20:
  - Micro-F1: 0.1923
  - Macro-F1: 0.1664
  - Tail Recall: 0.7469
- Threshold 0.25:
  - Micro-F1: 0.2224
  - Macro-F1: 0.1975
  - Tail Recall: 0.7469
- Threshold 0.30:
  - Micro-F1: 0.2555
  - Macro-F1: 0.2341
  - Tail Recall: 0.7469

### Observations
- Class-weighted loss strongly increases tail-label recall.
- However, this comes at a substantial cost in Micro-F1 compared to the oversampling-based runs.
- The model outputs are much more positive overall than in previous experiments, suggesting overcorrection toward rare labels.
- This indicates that weighting is effective for tail sensitivity, but currently too aggressive for balanced performance.

### Conclusion
Class-weighted loss successfully improves rare-label recall, but in its current form it overcompensates and degrades overall performance. Compared with oversampling, it appears less balanced, even though it achieves much higher tail recall.

---

## Experiment 11 – High-threshold analysis on class-weighted model

### Goal
Investigate whether higher thresholds improve the balance between overall performance and tail recall for the class-weighted model.

### Setup
- Same trained model as in Experiment 10
- No retraining
- Thresholds tested: 0.35–0.7

### Results (selected)

- Threshold 0.5:
  - Micro-F1: 0.3719
  - Macro-F1: 0.3455
  - Tail Recall: 0.7156

- Threshold 0.6:
  - Micro-F1: 0.4228
  - Macro-F1: 0.3881
  - Tail Recall: 0.5810

- Threshold 0.7:
  - Micro-F1: 0.4560
  - Macro-F1: 0.4219
  - Tail Recall: 0.5714

### Observations
- Increasing the threshold significantly improves Micro-F1 and Macro-F1.
- Tail recall remains high even at relatively large thresholds.
- The optimal threshold for the weighted model is substantially higher than for the baseline models.
- This indicates that class-weighted training shifts the calibration of model outputs.

### Conclusion
Contrary to initial expectations, the class-weighted model is not inherently worse than the oversampling-based approach. When evaluated with appropriate (higher) thresholds, it achieves substantially better macro-F1 and tail recall, while maintaining competitive micro-F1. This suggests that class-weighted loss is a strong candidate for tail-focused scenarios.

---

## Experiment 12 – Oversampling + class-weighted loss

**Date:** 2026-04-10

### Goal
Test whether combining oversampling with class-weighted loss further improves rare-label detection compared to either method alone.

### Setup
- Base training subset: 5000 samples
- Tail-containing examples duplicated once (oversampling)
- Oversampled train size: 5295
- Model: distilbert-base-uncased
- Task: multi-label classification
- Loss: BCEWithLogitsLoss with class-dependent positive weights
- Epochs: 3
- Batch size: 16

### Eval results (threshold = 0.5)
- Micro-F1: 0.3924
- Macro-F1: 0.3686
- Tail Recall: 0.7562

### Threshold sweep (selected)

- Threshold 0.5:
  - Micro-F1: 0.3924
  - Macro-F1: 0.3686
  - Tail Recall: 0.7562

- Threshold 0.6:
  - Micro-F1: 0.4322
  - Macro-F1: 0.3982
  - Tail Recall: 0.7312

- Threshold 0.7:
  - Micro-F1: 0.4579
  - Macro-F1: 0.4302
  - Tail Recall: 0.7216

### Observations
- Combining oversampling with weighted loss produces the highest macro-F1 observed so far.
- Tail recall remains very high even at larger thresholds.
- Compared to weighted loss alone, the combination slightly improves stability and overall performance.
- The model still requires higher thresholds for optimal performance.

### Conclusion
Oversampling and class-weighted loss are complementary techniques. Their combination yields the strongest performance for rare-label detection, achieving the best macro-F1 and tail recall among all tested methods.

---

## Experiment 13 – Per-class thresholding on oversampling + weighted model

**Date:** 2026-04-10

### Goal
Evaluate whether per-class thresholding further improves performance compared to a global threshold on the best-performing model.

### Setup
- Model: oversampling + class-weighted loss (Experiment 12)
- No retraining
- Default threshold for non-tail labels: 0.6–0.7
- Lower thresholds for tail labels: 0.5–0.6

### Results

- default=0.7, tail=0.5:
  - Micro-F1: 0.4458
  - Macro-F1: 0.4087
  - Tail Recall: 0.7562

- default=0.7, tail=0.6:
  - Micro-F1: 0.4518
  - Macro-F1: 0.4163
  - Tail Recall: 0.7312

- default=0.6, tail=0.5:
  - Micro-F1: 0.4276
  - Macro-F1: 0.3905
  - Tail Recall: 0.7562

### Observations
- Per-class thresholding slightly increases tail recall.
- However, this comes with a small decrease in macro-F1 and micro-F1.
- The best global threshold setting remains competitive with or better than per-class configurations.

### Conclusion
Per-class thresholding provides only marginal gains over a well-tuned global threshold. The primary performance improvements come from training-time strategies (oversampling and class-weighted loss), while thresholding plays a secondary role.

---

## Experiment 14 – Threshold calibration on held-out validation split

**Date:** 2026-04-17

### Goal
Evaluate whether threshold tuning on the validation set leads to overfitting, by separating threshold selection from final evaluation.

### Setup
- Model: oversampling + class-weighted loss (best performing model)
- Validation set split into two halves:
  - Calibration split (50%) for threshold selection
  - Held-out split (50%) for evaluation
- Thresholds tested: 0.3–0.7

### Calibration results
- Best threshold (by Macro-F1): 0.7
- Calibration Macro-F1: 0.4105
- Calibration Micro-F1: 0.4741
- Calibration Tail Recall: 0.7083

### Held-out evaluation
- Selected threshold: 0.7
- Micro-F1: 0.4425
- Macro-F1: 0.4358
- Tail Recall: 0.8472

### Observations
- The selected threshold remains consistent with earlier experiments.
- Performance on the held-out split does not degrade compared to the calibration split.
- Tail recall is even higher on the held-out data.
- This suggests that threshold tuning captures generalizable model behavior rather than overfitting.

### Conclusion
Separating threshold selection from evaluation confirms that the observed threshold effects are robust. The model maintains strong tail-label performance under a proper validation protocol.

---

## Experiment 15 – Threshold calibration stability across alternative validation split

**Date:** 2026-04-17

### Goal
Verify whether threshold selection remains stable across different validation splits.

### Setup
- Same model as Experiment 14 (oversampling + class-weighted loss)
- Alternative split strategy:
  - Calibration set: every second sample
  - Held-out set: complementary samples
- Thresholds tested: 0.3–0.7

### Calibration results
- Best threshold (by Macro-F1): 0.7
- Calibration Macro-F1: 0.3750
- Calibration Micro-F1: 0.4456
- Calibration Tail Recall: 0.4915

### Held-out evaluation
- Selected threshold: 0.7
- Micro-F1: 0.4700
- Macro-F1: 0.4266
- Tail Recall: 0.9500

### Observations
- The optimal threshold remains identical to Experiment 14 (0.7).
- Performance remains stable across different split strategies.
- Tail recall remains very high and even increases on the held-out set.
- Results suggest that threshold selection is not sensitive to a specific validation partition.

### Conclusion
Threshold calibration is robust across different validation splits. The observed improvements are not artifacts of a specific data partition, but reflect stable model behavior.

---

## Experiment 16 – Tail precision / recall / F1 analysis on OW model

**Date:** 2026-04-20

### Goal
Evaluate the precision–recall trade-off for tail labels on the best-performing model (oversampling + class-weighted loss).

### Setup
- Model: oversampling + class-weighted loss (Experiment 12)
- No retraining
- Thresholds tested: 0.3–0.7
- Metrics: tail precision, tail recall, tail F1

### Results

- Threshold 0.3:
  - Tail Precision: 0.1364
  - Tail Recall: 0.7562
  - Tail F1: 0.2312

- Threshold 0.4:
  - Tail Precision: 0.1939
  - Tail Recall: 0.7562
  - Tail F1: 0.3087

- Threshold 0.5:
  - Tail Precision: 0.2616
  - Tail Recall: 0.7562
  - Tail F1: 0.3888

- Threshold 0.6:
  - Tail Precision: 0.2912
  - Tail Recall: 0.7312
  - Tail F1: 0.4166

- Threshold 0.7:
  - Tail Precision: 0.3499
  - Tail Recall: 0.7216
  - Tail F1: 0.4713

### Observations
- Increasing the threshold steadily improves tail precision while only slightly reducing recall.
- Tail recall remains consistently high across all tested thresholds.
- Tail F1 improves monotonically with increasing threshold, reaching its maximum at 0.7.
- This indicates that the model captures meaningful signal for rare labels rather than relying on overprediction.

### Conclusion
The oversampling + class-weighted model achieves a strong and stable precision–recall trade-off for tail labels. Unlike earlier experiments, improvements in tail recall are not driven by excessive false positives, but by genuinely improved discrimination.

---


## Experiment 17 – Seed repeat of the best model

**Date:** 2026-04-23

### Goal
Check whether the best-performing setup remains stable under a different random seed.

### Setup
- Model: oversampling + class-weighted loss
- Same setup as Experiment 12
- Random seed: 123
- Evaluation threshold: 0.7

### Results
- Eval loss: 0.7968
- Eval Micro-F1 (threshold = 0.5): 0.3830
- Eval Macro-F1 (threshold = 0.5): 0.3543
- Eval Tail Recall (threshold = 0.5): 0.7216

### Thresholded evaluation
- Threshold: 0.7
- Micro-F1: 0.4690
- Macro-F1: 0.4289
- Tail Recall: 0.6904
- Max predicted probability on validation set: 0.9790
- Mean predicted probability on validation set: 0.2074

### Observations
- Results remain very close to the original best run.
- Macro-F1 and tail recall stay high under a different seed.
- This suggests that the best-performing configuration is reasonably stable and not the result of a lucky initialization.

### Conclusion
The oversampling + class-weighted setup appears robust across seeds, with consistent threshold behavior and stable rare-label performance.

---

## Experiment 18 – Seed repeat of the best model (seed = 7)

**Date:** 2026-04-27

### Goal
Further evaluate the stability of the best-performing setup under a different random seed.

### Setup
- Model: oversampling + class-weighted loss
- Same setup as Experiment 12
- Random seed: 7
- Evaluation threshold: 0.7

### Results
- Eval loss: 0.7843
- Eval Micro-F1 (threshold = 0.5): not recorded separately
- Eval Macro-F1 (threshold = 0.5): not recorded separately
- Eval Tail Recall (threshold = 0.5): not recorded separately

### Thresholded evaluation
- Threshold: 0.7
- Micro-F1: 0.4747
- Macro-F1: 0.4522
- Tail Recall: 0.7060
- Max predicted probability on validation set: 0.9835
- Mean predicted probability on validation set: 0.2087

### Observations
- Results remain in the same range as previous runs.
- Macro-F1 is slightly higher than in the earlier best run.
- Tail recall remains high.

### Conclusion
The best-performing setup remains stable under seed = 7 and continues to show strong macro-F1 and tail performance.

---

## Experiment 19 – Seed repeat of the best model (seed = 42)

**Date:** 2026-04-27

### Goal
Further evaluate the stability of the best-performing setup under another random seed.

### Setup
- Model: oversampling + class-weighted loss
- Same setup as Experiment 12
- Random seed: 42
- Evaluation threshold: 0.7

### Results
- Eval loss: 0.7857
- Eval Micro-F1 (threshold = 0.5): not recorded separately
- Eval Macro-F1 (threshold = 0.5): not recorded separately
- Eval Tail Recall (threshold = 0.5): not recorded separately

### Thresholded evaluation
- Threshold: 0.7
- Micro-F1: 0.4578
- Macro-F1: 0.4361
- Tail Recall: 0.7216
- Max predicted probability on validation set: 0.9804
- Mean predicted probability on validation set: 0.2044

### Observations
- Results remain very close to the earlier runs.
- Tail recall remains high.
- The overall behavior is consistent with the previous seed repeat.

### Conclusion
The best-performing setup appears stable under seed = 42 as well.

---

## Experiment 20 – Summary across seeds

**Date:** 2026-04-27

### Goal
Summarize the stability of the current best-performing setup across multiple random seeds.

### Setup
- Model: oversampling + class-weighted loss
- Evaluation threshold: 0.7
- Runs included:
  - original
  - seed = 123
  - seed = 7
  - seed = 42

### Results
- Micro-F1: 0.4648 ± 0.0084
- Macro-F1: 0.4369 ± 0.0107
- Tail Recall: 0.7099 ± 0.0149

### Observations
- Variation across seeds is small.
- Macro-F1 and tail recall remain consistently high.
- The current best setup is reasonably robust.

### Conclusion
The oversampling + class-weighted setup appears stable across seeds and remains the strongest candidate so far for the tail-focused scenario.

---

## Experiment 21 – Per-tail-label breakdown on the best model

**Date:** 2026-04-30

### Goal
Inspect which tail labels are learned well by the best-performing model, and which remain difficult.

### Setup
- Model: oversampling + class-weighted loss
- Evaluation threshold: 0.7
- Per-label precision / recall / F1 computed for the tail labels only

### Results
- pride: precision 0.7500, recall 0.7500, F1 0.7500
- remorse: precision 0.5000, recall 0.9231, F1 0.6486
- fear: precision 0.5455, recall 0.7500, F1 0.6316
- embarrassment: precision 0.4286, recall 0.6000, F1 0.5000
- nervousness: precision 0.2500, recall 1.0000, F1 0.4000
- desire: precision 0.2727, recall 0.7500, F1 0.4000
- grief: precision 0.0526, recall 1.0000, F1 0.1000
- relief: precision 0.0000, recall 0.0000, F1 0.0000

### Observations
- Tail-label performance is highly heterogeneous.
- Some rare labels (e.g. pride, remorse, fear) are learned relatively well.
- Others (especially grief and relief) remain difficult or unstable.
- This suggests that tail-label difficulty is not explained by frequency alone.

### Conclusion
The best-performing setup improves tail-label performance overall, but not uniformly. Some rare emotions remain substantially harder than others.

---

## Experiment 22 – Threshold calibration by Tail-F1

**Date:** 2026-04-30

### Goal
Check whether selecting the threshold by a tail-focused objective (Tail-F1) leads to a different optimum than selecting it by Macro-F1.

### Setup
- Model: oversampling + class-weighted loss
- Validation split into calibration and held-out halves
- Thresholds tested: 0.3–0.7
- Threshold selected by Tail-F1 on the calibration split

### Calibration results
- Threshold 0.3: Tail F1 = 0.2184
- Threshold 0.4: Tail F1 = 0.2747
- Threshold 0.5: Tail F1 = 0.3557
- Threshold 0.6: Tail F1 = 0.3765
- Threshold 0.7: Tail F1 = 0.4231

- Best threshold (by Tail-F1): 0.7

### Held-out evaluation
- Selected threshold: 0.7
- Micro-F1: 0.4425
- Macro-F1: 0.4358
- Tail Precision: 0.4044
- Tail Recall: 0.8472
- Tail F1: 0.5475

### Observations
- The best threshold remains 0.7 even when the calibration objective is tail-focused.
- Tail performance remains strong on the held-out split.
- This suggests that the selected threshold is robust not only for overall metrics, but also for the tail-focused scenario.

### Conclusion
Threshold selection appears stable across objectives: the same threshold emerges as optimal under both Macro-F1 and Tail-F1 based calibration. This strengthens confidence in the current best configuration.

---

## Experiment 23 – Weighted-only seed repeat (seed = 7)

**Date:** 2026-05-13

### Goal
Further evaluate the stability of the weighted-only configuration under a different random seed.

### Setup
- Model: class-weighted loss only
- Same base setup as Experiment 10
- Training subset: 5000 samples
- Validation subset: 500 samples
- Random seed: 7
- Evaluation threshold: 0.7

### Results
- Eval loss: 0.9359
- Thresholded evaluation:
  - Micro-F1: 0.4568
  - Macro-F1: 0.4285
  - Tail Recall: 0.5966
- Max predicted probability on validation set: 0.9773
- Mean predicted probability on validation set: 0.2285

### Observations
- Results remain in the same range as the original weighted-only run.
- Macro-F1 stays strong, while tail recall remains clearly above the plain baseline.
- The weighted-only setup appears reasonably stable, but tail performance is still lower than in the OW setting.

### Conclusion
The weighted-only configuration remains a viable tail-focused setup under seed = 7, but does not yet match the strongest OW results.

---

## Experiment 24 – Weighted-only seed repeat (seed = 42)

**Date:** 2026-05-13

### Goal
Further evaluate the stability of the weighted-only configuration under another random seed.

### Setup
- Model: class-weighted loss only
- Same base setup as Experiment 10
- Training subset: 5000 samples
- Validation subset: 500 samples
- Random seed: 42
- Evaluation threshold: 0.7

### Results
- Eval loss: 0.9301
- Thresholded evaluation:
  - Micro-F1: 0.4359
  - Macro-F1: 0.4189
  - Tail Recall: 0.7120
- Max predicted probability on validation set: 0.9758
- Mean predicted probability on validation set: 0.2278

### Observations
- This run again confirms that the weighted-only setup remains competitive at threshold 0.7.
- Tail recall is substantially higher here than in the original weighted-only run.
- However, performance appears somewhat more variable than in the OW configuration, especially for tail recall.

### Conclusion
The weighted-only setup remains strong across seeds, but its tail behavior appears less stable than OW.

---

## Experiment 25 – Weighted-only summary across runs

**Date:** 2026-05-13

### Goal
Summarize the stability of the weighted-only configuration across multiple runs.

### Setup
- Model: class-weighted loss only
- Evaluation threshold: 0.7
- Runs included:
  - original
  - seed = 7
  - seed = 42

### Results
- Micro-F1: 0.4496 ± 0.0118
- Macro-F1: 0.4231 ± 0.0049
- Tail Recall: 0.6267 ± 0.0750

### Observations
- The weighted-only configuration is fairly stable in Micro-F1 and Macro-F1.
- Tail Recall is more variable across seeds than in the OW setup.
- Compared to the current OW summary, weighted-only remains weaker on average in all three key metrics, and especially less stable in tail recall.

### Conclusion
The weighted-only configuration is a useful comparison point and remains a strong tail-focused baseline, but the current evidence still favors the OW setup as the main direction.

---

## Experiment 26 – OW seed repeat (seed = 99)

**Date:** 2026-05-20

### Goal
Further validate the selected main direction by testing the OW configuration under an additional random seed.

### Setup
- Model: oversampling + class-weighted loss
- Same setup as Experiment 12
- Random seed: 99
- Evaluation threshold: 0.7

### Results
- Eval loss: 0.7563
- Thresholded evaluation:
  - Micro-F1: 0.4753
  - Macro-F1: 0.4431
  - Tail Recall: 0.6964
- Max predicted probability on validation set: 0.9836
- Mean predicted probability on validation set: 0.2040

### Observations
- The result remains in the same range as the earlier OW seed runs.
- Micro-F1 is among the strongest observed values so far.
- Macro-F1 remains strong, while tail recall stays high.
- This further supports that the selected OW direction is stable across seeds.

### Conclusion
The additional seed repeat strengthens confidence in OW as the main experimental direction. The configuration continues to provide a strong and stable trade-off across the key metrics.

---

## Experiment 27 – Updated OW summary across runs

**Date:** 2026-05-20

### Goal
Update the multi-run summary of the selected main direction after adding one more OW seed run.

### Setup
- Model: oversampling + class-weighted loss
- Evaluation threshold: 0.7
- Runs included:
  - original
  - seed = 123
  - seed = 7
  - seed = 42
  - seed = 99

### Results
- Micro-F1: 0.4669 ± 0.0086
- Macro-F1: 0.4381 ± 0.0097
- Tail Recall: 0.7072 ± 0.0143

### Observations
- The updated OW summary remains highly stable across seeds.
- The new seed run does not change the overall picture, but further reinforces it.
- Tail recall remains consistently high with low variance.

### Conclusion
The additional run strengthens confidence that OW is a stable and robust main direction.

---

## Experiment 28 – Direct comparison of OW and weighted-only summaries

**Date:** 2026-05-20

### Goal
Compare the two selected candidate directions directly using their current multi-run summaries.

### Setup
- Weighted-only summary:
  - Micro-F1: 0.4496
  - Macro-F1: 0.4231
  - Tail Recall: 0.6267
- OW summary:
  - Micro-F1: 0.4669
  - Macro-F1: 0.4381
  - Tail Recall: 0.7072

### Results
- Delta Micro-F1: +0.0173
- Delta Macro-F1: +0.0150
- Delta Tail Recall: +0.0805

### Observations
- OW outperforms weighted-only in all three key metrics.
- The largest improvement appears in Tail Recall.
- Combined with the lower variance seen in the OW runs, this supports OW as the stronger main direction.

### Conclusion
The current evidence favors OW over weighted-only both in average performance and in stability, especially for the tail-focused objective.

---

## Experiment 29 – Visual comparison of OW and weighted-only multi-run summaries

**Date:** 2026-05-21

### Goal
Create a visual comparison of the two selected candidate directions based on their multi-run summaries.

### Setup
- Weighted-only summary:
  - Micro-F1: 0.4496 ± 0.0118
  - Macro-F1: 0.4231 ± 0.0049
  - Tail Recall: 0.6267 ± 0.0750
- OW summary:
  - Micro-F1: 0.4669 ± 0.0086
  - Macro-F1: 0.4381 ± 0.0097
  - Tail Recall: 0.7072 ± 0.0143

### Observations
- OW outperforms weighted-only in all three key metrics.
- The largest difference appears in Tail Recall.
- The Tail Recall variance is substantially smaller for OW than for weighted-only.
- The visual comparison reinforces OW as the stronger and more stable main direction.

### Conclusion
The visual summary supports the same conclusion as the numeric comparison: OW is currently the preferred main direction, while weighted-only remains a useful control setup.

---

## Experiment 30 – Tail-label error breakdown on OW model

**Date:** 2026-05-21

### Goal
Inspect label-level error patterns for the tail labels on the selected main direction (OW).

### Setup
- Model: oversampling + class-weighted loss
- Evaluation threshold: 0.7
- Metrics computed per tail label:
  - support
  - TP
  - FP
  - FN
  - precision
  - recall
  - F1

### Results
- pride: support 4, TP 3, FP 1, FN 1, precision 0.7500, recall 0.7500, F1 0.7500
- remorse: support 13, TP 12, FP 12, FN 1, precision 0.5000, recall 0.9231, F1 0.6486
- fear: support 8, TP 6, FP 5, FN 2, precision 0.5455, recall 0.7500, F1 0.6316
- embarrassment: support 5, TP 3, FP 4, FN 2, precision 0.4286, recall 0.6000, F1 0.5000
- nervousness: support 2, TP 2, FP 6, FN 0, precision 0.2500, recall 1.0000, F1 0.4000
- desire: support 8, TP 6, FP 16, FN 2, precision 0.2727, recall 0.7500, F1 0.4000
- grief: support 1, TP 1, FP 18, FN 0, precision 0.0526, recall 1.0000, F1 0.1000
- relief: support 1, TP 0, FP 7, FN 1, precision 0.0000, recall 0.0000, F1 0.0000

### Observations
- Tail-label performance is highly non-uniform.
- Some rare labels, especially pride, remorse, and fear, are handled relatively well.
- grief shows perfect recall but extremely poor precision, indicating severe overprediction.
- relief is not learned reliably at all in this slice.
- These results suggest that tail-label difficulty is not explained by rarity alone.

### Conclusion
The selected OW direction remains strong overall, but its tail-label behavior is heterogeneous. Some rare labels are already separated reasonably well, while others remain dominated by confusion and overprediction.

---

## Experiment 31 – False negative analysis for grief

**Date:** 2026-05-21

### Goal
Check whether the OW model misses true grief examples.

### Setup
- Model: oversampling + class-weighted loss
- Evaluation threshold: 0.7
- Target label: grief

### Results
- Number of grief false negatives: 0

### Observations
- In this validation slice, the model did not miss the single true grief example.

### Conclusion
For grief, the main problem is not false negatives but false positives.

---

## Experiment 32 – False positive analysis for grief

**Date:** 2026-05-21

### Goal
Inspect why the OW model overpredicts grief.

### Setup
- Model: oversampling + class-weighted loss
- Evaluation threshold: 0.7
- Target label: grief

### Results
- Number of grief false positives: 18

### Example patterns
Typical false positives included texts whose gold labels were closer to sadness or remorse, for example:
- “I've never been this sad in my life!” → true: sadness
- “Oh dear, The combination of drugs, alcohol and a cell phone has caused many regrets.” → true: remorse
- “I miss those days.” → true: sadness
- “I'm so sorry for your losses...” → true: caring, remorse

### Observations
- grief is often predicted together with sadness, remorse, and sometimes disappointment.
- The model appears to activate grief for broadly negative or loss-related language, even when the gold label is not grief.
- This suggests that the model has not learned a sufficiently narrow decision boundary for grief.

### Conclusion
The main grief failure mode is overprediction, not underdetection. grief appears to be semantically entangled with sadness- and remorse-like content.

---

## Experiment 33 – False negative analysis for relief

**Date:** 2026-05-21

### Goal
Inspect whether the OW model fails to detect true relief examples.

### Setup
- Model: oversampling + class-weighted loss
- Evaluation threshold: 0.7
- Target label: relief

### Results
- Number of relief false negatives: 1

### Example
- “try going outside for a long painful walk”
  - true: relief
  - predicted: caring
  - relief probability: 0.1015

### Observations
- The single true relief example in this slice was missed with low confidence.
- This suggests that relief is not being robustly recognized in the current setting.

### Conclusion
relief remains a difficult label for the OW setup, with weak positive detection in this validation slice.

---

## Experiment 34 – False positive analysis for relief

**Date:** 2026-05-21

### Goal
Inspect why the OW model overpredicts relief.

### Setup
- Model: oversampling + class-weighted loss
- Evaluation threshold: 0.7
- Target label: relief

### Results
- Number of relief false positives: 7

### Example patterns
Typical false positives included texts whose gold labels were closer to gratitude, joy, pride, admiration, or optimism, for example:
- “Any response helps and makes me feel like I’m not alone....thank you❤️” → true: gratitude
- “My blood pressure Edit: I'm just happy to be here.” → true: joy
- “I had a monster panic attack myself... I guess I should be proud, too!” → true: pride
- “Congrats, darling! ... I'm both happy for and proud of you” → true: excitement, joy, pride

### Observations
- relief is often predicted together with joy, pride, gratitude, admiration, or optimism.
- The model appears to treat relief as a broader “positive emotional release” category.
- This suggests strong semantic overlap in the learned representation.

### Conclusion
The main relief failure mode is semantic confusion with nearby positive labels rather than simple absence of signal.

---

## Experiment 35 – Label-specific threshold sweep for grief

**Date:** 2026-05-28

### Goal
Test whether the grief label can be improved by adjusting its threshold separately while keeping all other labels at the default OW threshold.

### Setup
- Model: oversampling + class-weighted loss
- Default threshold for all labels: 0.7
- Target label: grief
- grief threshold tested: 0.70, 0.75, 0.80, 0.85, 0.90, 0.95

### Results
- At threshold 0.70:
  - Micro-F1: 0.4572
  - Macro-F1: 0.4277
  - Tail Recall: 0.7216
  - grief precision: 0.0526
  - grief recall: 1.0000
  - grief F1: 0.1000
  - TP: 1, FP: 18, FN: 0

- At threshold 0.90:
  - Micro-F1: 0.4610
  - Macro-F1: 0.4343
  - Tail Recall: 0.7216
  - grief precision: 0.1667
  - grief recall: 1.0000
  - grief F1: 0.2857
  - TP: 1, FP: 5, FN: 0

- At threshold 0.95:
  - Micro-F1: 0.4614
  - Macro-F1: 0.4241
  - Tail Recall: 0.5966
  - grief precision: 0.0000
  - grief recall: 0.0000
  - grief F1: 0.0000
  - TP: 0, FP: 0, FN: 1

### Observations
- Increasing the grief threshold substantially reduces false positives.
- Up to 0.90, recall remains unchanged while precision and F1 improve clearly.
- At 0.95, the single true grief example is lost entirely.
- This suggests that grief is at least partly a calibration problem rather than only a representation problem.

### Conclusion
Grief appears to benefit from targeted label-level threshold adjustment. A higher label-specific threshold improves grief precision and F1 without harming recall up to a point.

---

## Experiment 36 – Label-specific threshold sweep for relief

**Date:** 2026-05-28

### Goal
Test whether the relief label can be improved by adjusting its threshold separately while keeping all other labels at the default OW threshold.

### Setup
- Model: oversampling + class-weighted loss
- Default threshold for all labels: 0.7
- Target label: relief
- relief threshold tested: 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90

### Results
Across all tested thresholds:
- relief precision: 0.0000
- relief recall: 0.0000
- relief F1: 0.0000

False positives decreased as the threshold increased:
- FP = 45 at threshold 0.3
- FP = 7 at threshold 0.7
- FP = 0 at threshold 0.9

However:
- TP remained 0 throughout
- FN remained 1 throughout

### Observations
- Changing the relief threshold only changes the number of false positives.
- The model never recovers the single true relief example at any tested threshold.
- This suggests that relief is not primarily a threshold-calibration problem.

### Conclusion
Relief does not benefit from simple label-specific threshold adjustment. Its difficulty likely comes from weak representation and/or semantic overlap with nearby positive labels.

---

## Experiment 37 – Visual comparison of label-specific threshold sweeps for grief and relief

**Date:** 2026-05-28

### Goal
Visualize whether grief and relief respond differently to targeted label-level threshold adjustment.

### Setup
- Model: oversampling + class-weighted loss
- Label-specific threshold sweeps for grief and relief
- Precision, recall, and F1 plotted against threshold values

### Observations
- grief shows a meaningful precision/F1 improvement as the threshold increases up to around 0.90, while recall remains intact.
- relief remains at zero precision, recall, and F1 across all tested thresholds.
- The visual comparison reinforces that these two problematic tail labels fail for different reasons.

### Conclusion
The threshold-sweep plots support a differentiated view of tail-label difficulty: grief can be partly improved through calibration, while relief likely requires a different kind of intervention.

---

## Experiment 38 – Clipped positive weights for OW setup

**Date:** 2026-06-04

### Goal
Test whether reducing the most extreme class weights helps mitigate overprediction in the selected OW setup.

### Setup
- Model: oversampling + class-weighted loss
- Original positive weights:
  - min: 2.2013
  - max: 293.1667
  - mean: 54.2542
- Clipped positive weights:
  - min: 2.2013
  - max: 50.0
  - mean: 31.9938

### Observations
- Clipping substantially reduced the most extreme class weights.
- This provides a simple way to test whether some of the tail-label problems are caused by overly aggressive weighting.

### Conclusion
The clipped-weight setup provides a controlled variant of OW for testing whether milder weighting improves precision on problematic labels.

---

## Experiment 39 – OW with clipped class weights

**Date:** 2026-06-04

### Goal
Evaluate whether clipping the positive class weights improves the OW setup.

### Setup
- Model: oversampling + class-weighted loss
- Positive weights clipped to max = 50.0
- Random seed: 1234
- Evaluation threshold: 0.7

### Results
- Eval loss: 0.6602
- Thresholded evaluation:
  - Micro-F1: 0.4645
  - Macro-F1: 0.4292
  - Tail Recall: 0.4716
- Max predicted probability on validation set: 0.9852
- Mean predicted probability on validation set: 0.1995

### Observations
- Compared to the original OW setup, clipped weights slightly improved Micro-F1 and Macro-F1.
- However, Tail Recall dropped substantially.
- This suggests that the clipping was too aggressive for the tail-focused objective.

### Conclusion
Simple global clipping of class weights does not appear to be a good trade-off in its current form: it improves overall metrics slightly, but sacrifices too much tail recall.

---

## Experiment 40 – Overall comparison: original OW vs clipped-weight OW

**Date:** 2026-06-04

### Goal
Compare the overall behavior of the original OW setup and the clipped-weight variant.

### Setup
- Original OW:
  - Micro-F1: 0.4572
  - Macro-F1: 0.4277
  - Tail Recall: 0.7216
- Clipped-weight OW:
  - Micro-F1: 0.4645
  - Macro-F1: 0.4292
  - Tail Recall: 0.4716

### Results
- Delta Micro-F1: +0.0073
- Delta Macro-F1: +0.0015
- Delta Tail Recall: -0.2500

### Observations
- Clipping yields a small gain in overall metrics.
- However, the tail recall drop is large.
- For the current research focus, this trade-off is unfavorable.

### Conclusion
The clipped-weight OW variant is not preferable to the original OW setup under the current tail-focused objective.

---

## Experiment 41 – Grief threshold sweep on clipped-weight OW model

**Date:** 2026-06-05

### Goal
Check whether the loss of grief recall in the clipped-weight OW model can be recovered by lowering the grief-specific threshold.

### Setup
- Model: clipped-weight OW
- Default threshold for all labels: 0.7
- Target label: grief
- grief threshold tested: 0.30, 0.40, 0.50, 0.60, 0.70

### Results
- At threshold 0.70:
  - Micro-F1: 0.4645
  - Macro-F1: 0.4292
  - Tail Recall: 0.4716
  - grief precision: 0.0000
  - grief recall: 0.0000
  - grief F1: 0.0000
  - TP: 0, FP: 1, FN: 1

- At threshold 0.50:
  - Micro-F1: 0.4618
  - Macro-F1: 0.4340
  - Tail Recall: 0.5966
  - grief precision: 0.0714
  - grief recall: 1.0000
  - grief F1: 0.1333
  - TP: 1, FP: 13, FN: 0

- At threshold 0.40:
  - Micro-F1: 0.4612
  - Macro-F1: 0.4334
  - Tail Recall: 0.5966
  - grief precision: 0.0625
  - grief recall: 1.0000
  - grief F1: 0.1176
  - TP: 1, FP: 15, FN: 0

### Observations
- Lowering the grief-specific threshold on the clipped model does recover the true grief example.
- However, this also reintroduces many false positives.
- Even after recovery, the clipped model remains weaker on grief than the original OW model with targeted thresholding.

### Conclusion
The clipped-weight OW model can recover grief recall through label-specific threshold adjustment, but this does not outperform the original OW setup. For grief, targeted calibration on the original OW model appears more promising than global weight clipping.

---

## Experiment 42 – Comparison of grief threshold sweeps: original OW vs clipped-weight OW

**Date:** 2026-06-05

### Goal
Compare whether grief is handled better by the original OW setup or by the clipped-weight OW setup after label-specific threshold adjustment.

### Setup
- Compare grief threshold sweeps on:
  - original OW
  - clipped-weight OW

### Observations
- In the original OW model, the best grief trade-off appears around threshold 0.90:
  - precision 0.1667
  - recall 1.0000
  - F1 0.2857
  - FP = 5

- In the clipped-weight OW model, the best grief recovery appears around threshold 0.50:
  - precision 0.0714
  - recall 1.0000
  - F1 0.1333
  - FP = 13

### Conclusion
For grief, the original OW model with targeted threshold adjustment remains clearly better than the clipped-weight OW variant. This suggests that simple global clipping is not the right fix for this label.

---

## Experiment 43 – Relief false positive true-label frequency analysis

**Date:** 2026-06-15

### Goal
Quantify which true labels appear most often among the relief false positives in the OW model.

### Setup
- Model: oversampling + class-weighted loss
- Evaluation threshold: 0.7
- Target label: relief
- Analysis restricted to false positive relief predictions

### Results
Number of relief false positives: 7

True-label frequencies among relief false positives:
- pride: 3
- joy: 2
- admiration: 1
- caring: 1
- excitement: 1
- gratitude: 1
- remorse: 1

### Observations
- relief false positives are dominated by nearby positive labels, especially pride and joy.
- The qualitative examples also show overlap with gratitude, admiration, and excitement.
- This supports the earlier hypothesis that relief is not mainly a threshold problem, but a semantic confusion problem with nearby positive emotional categories.

### Conclusion
The current OW model tends to use relief as a broader “positive emotional release” label, which causes systematic confusion with pride-, joy-, and gratitude-like examples.

---

## Experiment 44 – Grief best-threshold summary

**Date:** 2026-06-15

### Goal
Summarize the current best label-specific threshold candidate for grief on the original OW model.

### Setup
- Model: original oversampling + class-weighted loss
- Grief label-specific threshold sweep reused from Experiment 35
- Selection criteria:
  - best grief F1
  - best macro-F1 while keeping full grief recall

### Results
Both selection criteria identified the same threshold:

- Recommended grief threshold: 0.90
- Micro-F1: 0.4610
- Macro-F1: 0.4343
- Tail Recall: 0.7216
- grief precision: 0.1667
- grief recall: 1.0000
- grief F1: 0.2857
- TP: 1
- FP: 5
- FN: 0

### Observations
- The same threshold is selected both by grief-F1 and by macro-F1 under full grief recall.
- This gives a clear and stable current candidate for grief-specific calibration.
- Compared to the clipped-weight branch, the original OW model remains better for grief when targeted thresholding is used.

### Conclusion
For grief, the current best direction is the original OW setup with label-specific threshold 0.90.

---

## Experiment 45 – Targeted grief calibration candidate

**Date:** 2026-06-15

### Goal
Test whether applying the currently best grief-specific threshold candidate improves the overall OW setup compared to the default global threshold.

### Setup
- Model: original oversampling + class-weighted loss
- Baseline setup: global threshold = 0.70
- Candidate setup: grief threshold = 0.90, all other labels = 0.70

### Results
- OW global 0.70:
  - Micro-F1: 0.4572
  - Macro-F1: 0.4277
  - Tail Recall: 0.7216
  - grief precision: 0.0526
  - grief recall: 1.0000
  - grief F1: 0.1000
  - grief TP/FP/FN: 1 / 18 / 0

- OW grief 0.90:
  - Micro-F1: 0.4610
  - Macro-F1: 0.4343
  - Tail Recall: 0.7216
  - grief precision: 0.1667
  - grief recall: 1.0000
  - grief F1: 0.2857
  - grief TP/FP/FN: 1 / 5 / 0

### Observations
- Applying grief = 0.90 improves both Micro-F1 and Macro-F1 while preserving Tail Recall.
- grief precision and grief F1 improve substantially.
- False positives for grief drop strongly, while the true positive is preserved.

### Conclusion
A targeted grief-specific threshold of 0.90 is currently a strong candidate calibration setting on top of the original OW model.

---

## Experiment 46 – Relief false positive co-predicted label analysis

**Date:** 2026-06-15

### Goal
Quantify which labels the model most often predicts together with relief in relief false positive cases.

### Setup
- Model: original oversampling + class-weighted loss
- Evaluation threshold: 0.7
- Analysis restricted to relief false positives

### Results
Co-predicted label frequencies among relief false positives:
- joy: 5
- pride: 5
- admiration: 4
- gratitude: 4
- excitement: 2
- optimism: 1
- remorse: 1
- sadness: 1

### Observations
- relief false positives are most strongly associated with joy-, pride-, admiration-, and gratitude-like predictions.
- The qualitative examples support the same pattern.
- This indicates that the model tends to use relief as part of a broader positive emotional release cluster.

### Conclusion
The current OW model’s relief errors are consistent with semantic confusion among nearby positive labels, rather than simple threshold miscalibration.

---

## Experiment 47 – Relief positive-cluster summary

**Date:** 2026-06-30

### Goal
Quantify whether the relief false positive cases in the OW model are concentrated around a nearby positive label cluster.

### Setup
- Model: original oversampling + class-weighted loss
- Evaluation threshold: 0.7
- Target label: relief
- Positive cluster used for analysis:
  - joy
  - pride
  - admiration
  - gratitude
  - excitement
  - optimism

### Results
- In relief false positive cases, the proportion of true labels belonging to the positive cluster is:
  - 8 / 10 = 0.800
- In relief false positive cases, the proportion of co-predicted labels belonging to the positive cluster is:
  - 21 / 23 = 0.913

### Observations
- Most relief false positives occur in examples whose true labels already belong to a nearby positive cluster.
- Even more strongly, the model’s co-predictions in these cases are overwhelmingly drawn from the same positive cluster.
- This supports the interpretation that relief errors are structured and non-random.

### Conclusion
The relief false positives are strongly concentrated around a nearby positive emotional cluster, suggesting that the main problem is semantic confusion rather than threshold miscalibration.

---

## Experiment 48 – Grief candidate delta summary

**Date:** 2026-06-30

### Goal
Summarize the overall effect of applying the grief-specific threshold candidate (`grief = 0.90`) compared to the baseline global threshold setup.

### Setup
- Baseline: original OW model with global threshold = 0.70
- Candidate: original OW model with grief threshold = 0.90 and all other labels = 0.70

### Results
Baseline (`OW_global_0.70`):
- Micro-F1: 0.4572
- Macro-F1: 0.4277
- Tail Recall: 0.7216
- grief precision: 0.0526
- grief recall: 1.0000
- grief F1: 0.1000
- grief TP/FP/FN: 1 / 18 / 0

Candidate (`OW_grief_0.90`):
- Micro-F1: 0.4610
- Macro-F1: 0.4343
- Tail Recall: 0.7216
- grief precision: 0.1667
- grief recall: 1.0000
- grief F1: 0.2857
- grief TP/FP/FN: 1 / 5 / 0

Delta (candidate − baseline):
- Micro-F1: +0.0038
- Macro-F1: +0.0066
- Tail Recall: +0.0000
- grief precision: +0.1140
- grief recall: +0.0000
- grief F1: +0.1857
- grief FP: -13

### Observations
- The grief-specific candidate improves both Micro-F1 and Macro-F1.
- Tail Recall remains unchanged.
- grief precision and grief F1 improve substantially.
- The number of grief false positives drops strongly while preserving the true positive example.

### Conclusion
The `grief = 0.90` label-specific calibration is currently a strong candidate refinement of the original OW setup.

---

## Related Work Note – Comparison to *Handling Class Imbalance in Dimensional Emotion Recognition with Parameter-Efficient Fine-Tuning*

**Date:** 2026-06-30

### Goal
Relate the current findings of this project to a recent thesis on imbalance handling in dimensional emotion recognition.

### Observations
- The reviewed thesis studies imbalance in VAD regression, while the current project studies imbalance in multi-label emotion classification.
- Despite the task difference, both works suggest that imbalance is not only a simple frequency problem: the structure of the emotion / label space also matters.
- In the reviewed thesis, class-frequency weighting is weaker than structure-aware weighting in the continuous affective space.
- This is consistent with the current project’s finding that weighted-only training helps, but does not fully resolve the hardest tail-label cases.
- The current results further suggest that problematic tail labels are heterogeneous: grief behaves more like a calibration problem, whereas relief behaves more like a semantic confusion problem with nearby positive labels.

### Conclusion
The reviewed thesis supports the broader interpretation that imbalance handling should not be treated purely as class-frequency correction. In the current project as well, label-space structure and confusion patterns appear central to the remaining tail-label errors.

---

## Experiment 49 – Full GoEmotions dataset and label-space audit

**Date:** 2026-09-10

### Goal
Re-evaluate the dataset assumptions behind the earlier tail-label experiments using the complete GoEmotions simplified dataset, and inspect whether the emotion labels show structured and potentially asymmetric relationships.

### Setup
- Dataset: complete GoEmotions simplified dataset
- Splits:
  - train: 43,410 examples
  - validation: 5,426 examples
  - test: 5,427 examples
- Number of labels: 28
- No model training was performed in this experiment.
- Analyses:
  - per-label support across train / validation / test
  - verification of the previously selected tail labels
  - number of labels per example
  - train-set label co-occurrence matrix
  - directional conditional co-occurrence probabilities
  - qualitative inspection of selected grief, relief, remorse, and sadness examples

### Results

#### Tail-label support on the complete dataset

| Label | Train | Validation | Test | Total |
|---|---:|---:|---:|---:|
| grief | 77 | 13 | 6 | 96 |
| pride | 111 | 15 | 16 | 142 |
| relief | 153 | 18 | 11 | 182 |
| nervousness | 164 | 21 | 23 | 208 |
| embarrassment | 303 | 35 | 37 | 375 |
| remorse | 545 | 68 | 56 | 669 |
| fear | 596 | 90 | 78 | 764 |
| desire | 641 | 77 | 83 | 801 |

The eight least frequent non-neutral labels on the complete training split are exactly the same eight labels used in the previous experiments:
- grief
- pride
- relief
- nervousness
- embarrassment
- remorse
- fear
- desire

#### Number of labels per example

Training split:
- 1 label: 36,308 examples (83.64%)
- 2 labels: 6,541 examples (15.07%)
- 3 labels: 532 examples (1.23%)
- 4 labels: 28 examples (0.06%)
- 5 labels: 1 example

Mean number of labels per example:
- train: 1.177
- validation: 1.176
- test: 1.166

This shows that although GoEmotions is a multi-label dataset, most examples contain only one annotated label.

#### Selected directional label relationships

- grief → sadness:
  - co-occurrence: 22
  - P(sadness | grief) = 0.2857
  - P(grief | sadness) = 0.0166

- remorse → sadness:
  - co-occurrence: 60
  - P(sadness | remorse) = 0.1101
  - P(remorse | sadness) = 0.0452

- nervousness → fear:
  - co-occurrence: 34
  - P(fear | nervousness) = 0.2073
  - P(nervousness | fear) = 0.0570

- pride → admiration:
  - co-occurrence: 23
  - P(admiration | pride) = 0.2072
  - P(pride | admiration) = 0.0056

- relief → joy:
  - co-occurrence: 9
  - P(joy | relief) = 0.0588
  - P(relief | joy) = 0.0062

- relief → gratitude:
  - co-occurrence: 10
  - P(gratitude | relief) = 0.0654
  - P(relief | gratitude) = 0.0038

- relief and pride did not co-occur in the training split.

### Qualitative observations

- grief + sadness examples are mostly clearly related to death, loss, missing someone, condolences, or other loss-related negative experiences.
- This supports the interpretation that grief and sadness are related, but grief appears to be a more specific category. The strong asymmetry between P(sadness | grief) and P(grief | sadness) is consistent with this interpretation.

- relief examples often describe a negative, uncertain, or stressful situation becoming resolved or less threatening.
- relief sometimes co-occurs with joy or gratitude, but the co-occurrence rates are relatively low.
- This is notable because earlier OW-model error analysis showed that relief false positives were often associated with joy, pride, gratitude, admiration, and other nearby positive labels.

- remorse examples frequently contain expressions such as “sorry”, “apologies”, or “regret”.
- Some of these examples appear closer to apology, politeness, sympathy, or acknowledgement of a mistake than to a narrow psychological interpretation of remorse.
- This suggests that the discrete annotation labels may contain semantic overlap and annotation-related ambiguity.

### Observations
- The earlier 5000/500 subset substantially underestimated the available support for the rarest labels. In particular, the full validation split contains 13 grief and 18 relief examples instead of only one example each.
- The previous tail-label selection remains valid on the complete training dataset.
- Strong label imbalance remains present even with the complete dataset.
- Most samples contain only one annotated label, which limits how directly label co-occurrence can be interpreted as the full relationship between underlying emotions.
- Several label relationships are clearly asymmetric, suggesting that simple symmetric similarity between labels may not fully describe the structure of the emotion space.
- The qualitative examples indicate that some discrete labels have overlapping or context-dependent meanings.

### Conclusion
The full-dataset audit confirms that the previously selected tail labels are appropriate, but also shows that the earlier detailed grief and relief conclusions were based on unnecessarily small validation support and should be re-evaluated using the complete dataset.

The label-space analysis provides initial evidence that emotion-label relationships are structured and often asymmetric. In addition, the qualitative examples suggest that some discrete labels do not correspond to completely isolated emotional categories.

These findings support the next research direction: first re-establish the baseline models on the complete GoEmotions dataset, and then investigate whether a representation or inference method that incorporates continuous or structured relationships between emotion labels can improve the handling of rare and semantically overlapping labels.

---

## Experiment 50 – Full-dataset plain DistilBERT baseline

**Date:** 2026-09-10

### Goal
Establish a stronger and more reliable plain DistilBERT baseline using the complete official GoEmotions train, validation and test splits.

The earlier baseline experiments were based mainly on a 5,000-example training subset and a 500-example validation subset, which provided very limited support for the rarest labels.

### Setup
- Dataset: GoEmotions simplified
- Train size: 43,410
- Validation size: 5,426
- Test size: 5,427
- Model: distilbert-base-uncased
- Task: 28-label multi-label classification
- Loss: BCEWithLogitsLoss
- Epochs: 3
- Batch size: 16
- Learning rate: 2e-5
- Maximum sequence length: 128
- Random seed: 42
- Threshold selection: validation Macro-F1
- Test split used only after threshold selection

### Training results

| Epoch | Training loss | Validation loss |
|---|---:|---:|
| 1 | 0.093426 | 0.088851 |
| 2 | 0.081178 | 0.084007 |
| 3 | 0.072051 | 0.084055 |

The lowest validation loss was reached after epoch 2, so the corresponding checkpoint was selected as the final model.

### Validation threshold sweep

The best global threshold according to validation Macro-F1 was 0.15.

At threshold = 0.15:
- Micro-F1: 0.5791
- Macro-F1: 0.4712
- Tail Precision: 0.3757
- Tail Recall: 0.3482
- Tail F1: 0.3467

### Test results

Using the validation-selected threshold of 0.15:

- Micro-F1: 0.5739
- Macro-F1: 0.4626
- Tail Precision: 0.3380
- Tail Recall: 0.3374
- Tail F1: 0.3212

### Observations
- Training on the complete dataset produces a substantially stronger plain baseline than the earlier subset-based experiments.
- Validation performance stabilizes after approximately two epochs.
- The optimal global threshold for the plain model is 0.15, which is much lower than the threshold previously used for the weighted / OW models.
- Validation and test performance are relatively close, suggesting that the selected threshold generalizes reasonably well.
- Tail-label performance remains considerably weaker than overall performance, despite the much larger training set.
- This confirms that increased training support helps rare-label recognition substantially, but does not eliminate the tail-label problem.

### Conclusion
The complete-dataset plain DistilBERT model provides a substantially stronger and more reliable baseline than the earlier subset-based experiments.

The model achieves good overall performance, but tail-label performance remains substantially lower, leaving room for imbalance-aware methods such as oversampling and class-weighted loss.

The next step is to train the OW configuration on the same complete dataset and compare it directly against this baseline under the same validation/test protocol.

---

## Experiment 51 – Full-dataset OW baseline

**Date:** 2026-09-10

### Goal
Evaluate the oversampling + class-weighted loss (OW) configuration on the complete GoEmotions dataset using the same training and evaluation protocol as the full-dataset plain baseline.

### Setup
- Dataset: GoEmotions simplified
- Original train size: 43,410
- OW train size after tail-example oversampling: 45,943
- Validation size: 5,426
- Test size: 5,427
- Model: distilbert-base-uncased
- Task: 28-label multi-label classification
- Tail-containing examples duplicated once
- Loss: BCEWithLogitsLoss with class-dependent positive weights
- Positive weights computed from the oversampled training set
- pos_weight range:
  - min: 2.2119
  - max: 297.3312
  - mean: 54.5409
- Epochs: 3
- Batch size: 16
- Learning rate: 2e-5
- Maximum sequence length: 128
- Random seed: 42
- Threshold selection: validation Macro-F1
- Test split used only after threshold selection

### Training results

| Epoch | Training loss | Validation loss |
|---|---:|---:|
| 1 | 0.629487 | 0.590996 |
| 2 | 0.506744 | 0.570996 |
| 3 | 0.412403 | 0.595926 |

The lowest validation loss was reached after epoch 2, so the corresponding checkpoint was selected as the final model.

### Validation threshold sweep

The best global threshold according to validation Macro-F1 was 0.90.

At threshold = 0.90:
- Micro-F1: 0.5025
- Macro-F1: 0.4895
- Tail Precision: 0.3972
- Tail Recall: 0.6254
- Tail F1: 0.4747

### Test results

Using the validation-selected threshold of 0.90:

- Micro-F1: 0.4913
- Macro-F1: 0.4721
- Tail Precision: 0.3308
- Tail Recall: 0.5986
- Tail F1: 0.4122

### Comparison with full-dataset plain baseline

| Metric | Plain | OW |
|---|---:|---:|
| Threshold | 0.15 | 0.90 |
| Micro-F1 | 0.5739 | 0.4913 |
| Macro-F1 | 0.4626 | 0.4721 |
| Tail Precision | 0.3380 | 0.3308 |
| Tail Recall | 0.3374 | 0.5986 |
| Tail F1 | 0.3212 | 0.4122 |

### Observations
- OW substantially improves rare-label recall on the complete dataset.
- Tail Recall increases from 0.3374 to 0.5986.
- Tail F1 also improves clearly, from 0.3212 to 0.4122.
- Macro-F1 improves slightly.
- Micro-F1 decreases substantially, indicating that the increased tail sensitivity comes at a cost in overall prediction quality.
- Tail Precision remains similar between the two models.
- The optimal global threshold for OW is much higher than for the plain model (0.90 vs 0.15), confirming that class-weighted training strongly shifts the output score distribution.
- The result shows that OW remains effective for the rare-label objective even when much more training data is available, but the trade-off with overall performance is stronger than the earlier subset-based experiments suggested.

### Conclusion
On the complete GoEmotions dataset, OW provides a clear improvement in rare-label detection compared with the plain DistilBERT baseline.

The strongest gain is in Tail Recall and Tail F1, while Micro-F1 decreases substantially. Therefore, OW should not be interpreted as a universally better model, but as a tail-focused configuration that trades some overall performance for substantially stronger rare-label sensitivity.

These results provide a stronger full-dataset baseline for the next stage of the project, where structured or continuous emotion-label relationships can be investigated as a possible way to improve difficult tail labels without relying only on more aggressive imbalance correction.

---

## Experiment 52 – Exploratory geometry of text, label, and joint text-label spaces

**Date:** 2026-09-21

### Motivation

The previous error analyses suggested that fine-grained GoEmotions labels are not independent: several rare labels are systematically confused with semantically related emotions (e.g. grief/sadness, nervousness/fear, pride/admiration).

Before designing a structured or continuous label representation, I ran an exploratory clustering analysis to compare:

1. the semantic structure of the texts alone,
2. the structure induced by the gold multi-label annotations,
3. and a joint text + label representation.

The goal was not to estimate the "true number of human emotions", but to investigate how different the geometry of the text space and annotation space is, and whether a stable intermediate structure appears when both information sources are combined.

---

### A – Text-only representation

Each training example was represented with a normalized `all-MiniLM-L6-v2` sentence embedding (384 dimensions).

The embeddings were reduced to 50 dimensions with PCA before clustering.

- Train examples: 43,410
- Original embedding size: 384
- PCA dimensions: 50
- Explained variance retained by PCA: 0.4708

HDBSCAN settings:

- `min_cluster_size = 100`
- `min_samples = 20`
- Euclidean distance
- EOM cluster selection

Result:

- Number of clusters: 2
- Noise examples: 38,951
- Noise ratio: 0.8973

The result was stable for `min_cluster_size` values from 50 to 500: HDBSCAN continued to return 2 clusters with approximately the same noise ratio.

K-Means was also tested for `k = 2..30`.

The highest silhouette score was only:

- `k = 2`: 0.0951

All other values were approximately 0.04–0.06.

This indicates that the general-purpose semantic text embedding space does not contain a strong discrete cluster structure corresponding naturally to many emotion categories. The HDBSCAN clusters also appeared to partially reflect lexical/style regularities rather than pure emotion structure.

This does **not** imply that emotions are inherently continuous; it only shows that a general semantic sentence embedding does not separate the GoEmotions examples into strong discrete emotion clusters.

---

### B – Label-only representation

Each example was represented only by its 28-dimensional multi-hot GoEmotions annotation vector.

There were:

- 43,410 examples
- 28 label dimensions
- 711 unique multi-label annotation patterns

Because approximately 84% of GoEmotions examples are single-label, many examples occupy exactly the same position in this space.

With HDBSCAN (`min_cluster_size = 100`):

- Number of clusters: 35
- Noise examples: 3,629
- Noise ratio: 0.0836

Parameter sweep:

| min_cluster_size | clusters | noise ratio |
|---:|---:|---:|
| 50 | 65 | 0.0666 |
| 100 | 35 | 0.0836 |
| 200 | 27 | 0.0815 |
| 300 | 23 | 0.0967 |
| 500 | 20 | 0.1144 |
| 750 | 16 | 0.1730 |
| 1000 | 13 | 0.1816 |

The label-only space is therefore strongly discrete compared with the text-only space.

However, this result should not be interpreted as discovering a latent number of emotions: many clusters correspond directly to frequent exact annotation patterns such as single labels or common label combinations.

The main observation is that the **annotation-space geometry is substantially more discrete than the general text-semantic geometry**.

---

### C – Initial joint text + label representation

An initial joint representation concatenated:

- PCA-reduced text embeddings
- standardized multi-hot label vectors

with a weighting parameter:

`joint = [text ; alpha * labels]`

The first version used `StandardScaler` independently on both blocks.

This produced an abrupt structural change at relatively small `alpha` values. Further inspection showed that standardizing highly imbalanced binary label dimensions strongly amplifies rare positive labels. For example, a positive value for an extremely rare label receives a very large z-score.

Therefore the apparent sharp transition in this initial experiment was considered partly a scaling artifact and was not used for substantive conclusions.

---

### C2 – L2-normalized joint representation

The joint representation was redesigned to avoid rare-label amplification.

Processing:

1. normalized MiniLM sentence embeddings
2. PCA to 50 dimensions
3. L2-normalize each text vector
4. convert annotations to 28-dimensional multi-hot vectors
5. L2-normalize each label vector
6. concatenate:

`joint(alpha) = [text_L2 ; alpha * label_L2]`

With this representation:

- mean text-vector norm = 1.0
- mean label-vector norm = 1.0

Combined vector norms matched the expected values:

- alpha = 0.0 → 1.0000
- alpha = 0.5 → 1.1180
- alpha = 1.0 → 1.4142
- alpha = 2.0 → 2.2361

This confirmed that `alpha` now controls the relative contribution of the label block in an interpretable way.

---

### Broad alpha sweep

HDBSCAN results:

| alpha | clusters | noise ratio |
|---:|---:|---:|
| 0.00 | 2 | 0.9602 |
| 0.10 | 2 | 0.9621 |
| 0.25 | 2 | 0.9616 |
| 0.50 | 2 | 0.9422 |
| 0.75 | 2 | 0.8116 |
| 1.00 | 13 | 0.7860 |
| 1.50 | 27 | 0.1539 |
| 2.00 | 38 | 0.0996 |
| 3.00 | 37 | 0.1209 |
| 5.00 | 36 | 0.1228 |
| 10.00 | 36 | 0.1228 |

Three broad regimes appeared:

1. **Text-dominated (`alpha < ~1`)**
   - very few clusters
   - very high noise

2. **Transition region (`alpha ≈ 1–1.5`)**
   - rapid increase in cluster coverage
   - emergence of many emotion-related clusters

3. **Label-dominated (`alpha >= ~2`)**
   - approximately 36–38 clusters
   - approximately 10–12% noise
   - structure approaches the label-only space

Cluster assignments at high alpha were highly stable:

- ARI(1.5, 2.0) = 0.926
- ARI(1.5, 3.0) = 0.946
- ARI(2.0, 3.0) = 0.970
- ARI(3.0, 5.0) = 0.992
- ARI(5.0, 10.0) = 1.000

---

### Detailed transition sweep

The transition region was examined more densely:

| alpha | clusters | noise ratio | clustered ratio |
|---:|---:|---:|---:|
| 0.75 | 2 | 0.8116 | 0.1884 |
| 0.85 | 2 | 0.8169 | 0.1831 |
| 0.90 | 9 | 0.9126 | 0.0874 |
| 0.95 | 3 | 0.5306 | 0.4694 |
| 1.00 | 13 | 0.7860 | 0.2140 |
| 1.05 | 18 | 0.7464 | 0.2536 |
| 1.10 | 19 | 0.6363 | 0.3637 |
| 1.20 | 22 | 0.4008 | 0.5992 |
| 1.30 | 24 | 0.2632 | 0.7368 |
| 1.40 | 24 | 0.1875 | 0.8125 |
| 1.50 | 27 | 0.1539 | 0.8461 |

The region around `alpha ≈ 0.9–1.0` was unstable, suggesting sensitivity of the density structure while the influence of text and labels becomes comparable.

Above approximately `alpha = 1.05`, a much more consistent pattern appeared.

---

### Stability of non-noise clusters

Because HDBSCAN labels unassigned examples as `-1`, ordinary ARI can be dominated by changes in the large noise set. Therefore ARI was also calculated only on examples assigned to a cluster in both adjacent solutions.

Non-noise ARI:

- 1.00 → 1.05: 0.870
- 1.05 → 1.10: 0.999
- 1.10 → 1.20: 0.998
- 1.20 → 1.30: 0.994
- 1.30 → 1.40: ~1.000
- 1.40 → 1.50: 0.989

This suggests that once examples enter the emerging cluster structure, the cluster organization itself remains highly stable. Increasing `alpha` mainly causes additional examples to become incorporated into an already largely stable structure, rather than repeatedly reorganizing the existing clusters.

Cluster-overlap heatmaps for `1.2 → 1.3` and `1.3 → 1.5` showed the same pattern: most established clusters mapped strongly onto a corresponding cluster at the next alpha value.

---

### Qualitative structure

UMAP visualizations showed a clear progression:

- low alpha: mostly continuous text-semantic space
- intermediate alpha: multiple emotion-related islands begin to emerge
- higher alpha: increasingly discrete annotation-like regions

At intermediate alpha values, several clusters were semantically interpretable rather than being arbitrary partitions.

Observed examples included clusters dominated by:

- fear
- disgust
- remorse
- amusement
- optimism
- caring

and mixed clusters containing semantically related labels such as:

- curiosity + confusion
- sadness + disappointment
- joy + excitement
- anger + annoyance
- gratitude + admiration

A sampled fear cluster was also semantically coherent at the text level, containing expressions such as being scared, terrified, horrified, or worried.

This suggests that at least some joint-space clusters are supported simultaneously by both text semantics and annotation structure.

---

### Interpretation

The experiments reveal a large geometric difference between the two representations:

- general text-semantic space is relatively continuous and weakly clusterable;
- gold annotation space is highly discrete;
- a joint representation exhibits a transition between these two geometries.

Importantly, the transition does not simply produce arbitrary new partitions. Above approximately `alpha = 1.05`, already-clustered examples retain highly stable group membership while additional examples progressively join the structure.

This is consistent with the hypothesis that fine-grained emotion labels may be better viewed as a **structured label space** rather than as 28 completely independent binary targets.

However, this experiment does **not** establish:

- the true number of human emotions,
- an optimal psychological emotion representation,
- or that `alpha ≈ 1.2–1.5` has any intrinsic psychological meaning.

`alpha` is an artificial weighting parameter of this exploratory representation.

The result should therefore be treated as evidence motivating further study of structured or learned emotion representations, not as a final emotion taxonomy.

---

### Main takeaway

The text-only and annotation-only representations have substantially different geometries.

A controlled L2-normalized joint representation reveals a stable intermediate structure in which semantically related emotions can form persistent regions. This provides additional motivation for investigating learned label embeddings or latent emotion representations that preserve fine-grained GoEmotions outputs while explicitly modelling relationships between labels.

### Next steps

- Continue the literature review on label embeddings, label dependency modelling, continuous/dimensional emotion representations, and long-tail emotion classification.
- Compare the observed empirical structure with structures proposed in prior emotion-representation literature.
- Design a learned label-embedding / latent emotion-space pilot rather than manually defining the relationships.
- Later validate promising supervised methods with multi-label stratified cross-validation and an untouched final test set.

---

## Experiment 53 – Empirical, semantic, and hybrid label-relation construction

**Date:** 2026-10-15

### Goal

Construct the label-relation matrices required by the proposed structured-label method and evaluate whether empirical co-occurrence and external semantic information provide complementary views of the GoEmotions label space.

### Setup

- Dataset: complete GoEmotions simplified dataset
- Train split: 43,410 examples
- Validation split: 5,426 examples
- Test split: 5,427 examples
- Number of classifier labels: 28
- Structural emotion space: 27 non-neutral labels
- Mean labels per training example: 1.1772

Tail labels:
- grief
- pride
- relief
- nervousness
- embarrassment
- remorse
- fear
- desire

Empirical structure:
- Computed from the official training split only
- Pairwise relation measure: Jaccard similarity of positive-example sets

Semantic structure:
- Natural-language emotion definitions from the original GoEmotions taxonomy
- Encoder: `sentence-transformers/all-mpnet-base-v2`
- Encoder kept frozen
- Embedding dimensionality: 768
- Pairwise relation measure: cosine similarity
- Negative similarities clipped to zero
- Neutral excluded from the semantic structure

Normalization:
- Empirical and semantic matrices normalized independently using off-diagonal min-max normalization
- Diagonal excluded from structural relations

Exploratory hybrid structure:

`S_hybrid = alpha * S_empirical + (1 - alpha) * S_semantic`

with:

`alpha = 0.5`

This alpha value is exploratory only and is not treated as the final selected hyperparameter.

### Dataset and tail-set checks

The full training split contained the following tail-label frequencies:

| Label | Train count |
|---|---:|
| grief | 77 |
| pride | 111 |
| relief | 153 |
| nervousness | 164 |
| embarrassment | 303 |
| remorse | 545 |
| fear | 596 |
| desire | 641 |

The eight least frequent non-neutral labels exactly matched the previously defined tail set.

The training-label matrix had shape:

`(43410, 28)`

and the mean number of labels per example was:

`1.1772`

The raw co-occurrence matrix passed the diagonal consistency check: each diagonal value matched the corresponding training-label frequency.

### Empirical-relation distribution

Off-diagonal Jaccard similarities:

- minimum: 0.000000
- 10th percentile: 0.000000
- 25th percentile: 0.001173
- median: 0.003380
- 75th percentile: 0.006623
- 90th percentile: 0.012424
- 95th percentile: 0.022561
- maximum: 0.071391
- mean: 0.005903
- standard deviation: 0.008921
- zero fraction: 0.1225

The empirical relation matrix is therefore sparse and strongly right-skewed.

The strongest empirical label pairs included:

1. anger – annoyance: 0.071391
2. confusion – curiosity: 0.063340
3. disappointment – sadness: 0.054021
4. fear – nervousness: 0.046832
5. admiration – gratitude: 0.042837
6. annoyance – disapproval: 0.041261
7. excitement – joy: 0.038756
8. admiration – approval: 0.036055
9. caring – optimism: 0.034911
10. remorse – sadness: 0.033131

Selected empirical tail-label neighbours included:

- grief:
  - sadness: 0.015930
  - remorse: 0.004847
  - nervousness: 0.004167
  - disappointment: 0.002981
  - embarrassment: 0.002639

- pride:
  - optimism: 0.005945
  - admiration: 0.005453
  - joy: 0.003854
  - excitement: 0.003122
  - gratitude: 0.002893

- relief:
  - joy: 0.005639
  - caring: 0.004862
  - gratitude: 0.003565
  - nervousness: 0.003165
  - excitement: 0.002991

- nervousness:
  - fear: 0.046832
  - sadness: 0.006077
  - disappointment: 0.004909
  - grief: 0.004167
  - caring: 0.003208

- remorse:
  - sadness: 0.033131
  - caring: 0.008653
  - disappointment: 0.008338
  - optimism: 0.008061
  - embarrassment: 0.007126

- fear:
  - nervousness: 0.046832
  - sadness: 0.007866
  - disgust: 0.007252
  - surprise: 0.005464
  - embarrassment: 0.004469

- desire:
  - optimism: 0.029657
  - love: 0.010000
  - admiration: 0.006965
  - realization: 0.006901
  - excitement: 0.006739

### Semantic-relation construction

All 27 non-neutral GoEmotions labels had corresponding official natural-language definitions.

The definitions were encoded using `all-mpnet-base-v2`.

Resulting semantic embedding shape:

`(27, 768)`

Mean embedding norm after normalization:

`1.0`

Semantic matrix checks:

- symmetric: True
- diagonal all ones: True
- negative cosine values before clipping: 0

Off-diagonal cosine similarity statistics:

- minimum: 0.080416
- 10th percentile: 0.250171
- 25th percentile: 0.316005
- median: 0.408023
- 75th percentile: 0.491609
- 90th percentile: 0.581750
- 95th percentile: 0.628028
- maximum: 0.852502
- mean: 0.410658
- standard deviation: 0.129999
- zero fraction: 0.0000

The semantic relation matrix is substantially denser than the empirical co-occurrence structure.

The strongest semantic label pairs included:

1. grief – sadness: 0.852502
2. fear – nervousness: 0.814040
3. anger – disgust: 0.781046
4. gratitude – joy: 0.748078
5. joy – love: 0.735515
6. joy – pride: 0.735230
7. approval – disapproval: 0.693542
8. excitement – optimism: 0.689041
9. anger – annoyance: 0.687259
10. gratitude – love: 0.686284

Selected semantic tail-label neighbours included:

- grief:
  - sadness: 0.852502
  - anger: 0.648707
  - disappointment: 0.639776
  - fear: 0.603060
  - desire: 0.592873

- pride:
  - joy: 0.735230
  - gratitude: 0.649770
  - admiration: 0.607310
  - optimism: 0.601285
  - excitement: 0.596545

- relief:
  - joy: 0.527868
  - nervousness: 0.500457
  - gratitude: 0.461755
  - optimism: 0.459826
  - fear: 0.452323

- nervousness:
  - fear: 0.814040
  - embarrassment: 0.588349
  - surprise: 0.518673
  - grief: 0.518189
  - anger: 0.511474

- embarrassment:
  - nervousness: 0.588349
  - fear: 0.557656
  - remorse: 0.525830
  - surprise: 0.468732
  - anger: 0.428670

- remorse:
  - sadness: 0.557688
  - grief: 0.553530
  - anger: 0.538095
  - embarrassment: 0.525830
  - desire: 0.496004

- fear:
  - nervousness: 0.814040
  - surprise: 0.656362
  - grief: 0.603060
  - anger: 0.592756
  - embarrassment: 0.557656

- desire:
  - disappointment: 0.641336
  - anger: 0.623836
  - optimism: 0.601925
  - grief: 0.592873
  - joy: 0.583525

### Empirical vs semantic agreement

The empirical and semantic relation matrices were positively but only moderately associated across the 351 unique unordered emotion-label pairs.

Results:

- Number of unique label pairs: 351
- Pearson correlation: r = 0.3219, p = 6.621e-10
- Spearman correlation: rho = 0.2725, p = 2.154e-07

This indicates that the two relation sources capture partly overlapping but substantially non-identical information about the GoEmotions label space.

The positive association shows that they are not unrelated, while the moderate correlation suggests that the semantic matrix is not simply reproducing empirical co-occurrence.

### Normalization

Both relation matrices were independently normalized using off-diagonal min-max normalization.

Empirical normalization range:
- minimum: 0.000000
- maximum: 0.071391

Semantic normalization range:
- minimum: 0.080416
- maximum: 0.852502

After normalization:

- empirical matrix symmetric: True
- empirical off-diagonal min: 0.0
- empirical off-diagonal max: 1.0
- empirical diagonal: 0

- semantic matrix symmetric: True
- semantic off-diagonal min: 0.0
- semantic off-diagonal max: 1.0
- semantic diagonal: 0

### Exploratory hybrid results

Using `alpha = 0.5`, the empirical and semantic matrices were combined with equal weight.

The strongest hybrid relationships were:

1. anger – annoyance: 0.892989
2. fear – nervousness: 0.803090
3. disappointment – sadness: 0.689849
4. excitement – joy: 0.636979
5. anger – disgust: 0.614626
6. grief – sadness: 0.611573
7. admiration – gratitude: 0.608019
8. confusion – curiosity: 0.599616
9. gratitude – joy: 0.560662
10. joy – love: 0.555320
11. desire – optimism: 0.545437
12. remorse – sadness: 0.541119
13. annoyance – disgust: 0.517298
14. amusement – joy: 0.514521
15. annoyance – disapproval: 0.478893
16. gratitude – love: 0.471420
17. admiration – approval: 0.466524
18. annoyance – disappointment: 0.458892
19. admiration – love: 0.457544
20. caring – optimism: 0.455660

Selected hybrid tail-label neighbours were:

- grief:
  - sadness: 0.611573
  - disappointment: 0.383115
  - anger: 0.368023
  - desire: 0.341633
  - remorse: 0.340331

- pride:
  - joy: 0.451045
  - gratitude: 0.388975
  - admiration: 0.379404
  - optimism: 0.378952
  - excitement: 0.356107

- relief:
  - joy: 0.329263
  - nervousness: 0.294181
  - gratitude: 0.271922
  - optimism: 0.261898
  - love: 0.245288

- nervousness:
  - fear: 0.803090
  - embarrassment: 0.343965
  - grief: 0.312682
  - relief: 0.294181
  - sadness: 0.290947

- embarrassment:
  - nervousness: 0.343965
  - fear: 0.340361
  - remorse: 0.338356
  - surprise: 0.266921
  - disgust: 0.263142

- remorse:
  - sadness: 0.541119
  - grief: 0.340331
  - embarrassment: 0.338356
  - disappointment: 0.317739
  - anger: 0.306354

- fear:
  - nervousness: 0.803090
  - surprise: 0.411252
  - anger: 0.348017
  - embarrassment: 0.340361
  - grief: 0.338462

- desire:
  - optimism: 0.545437
  - disappointment: 0.407531
  - love: 0.384786
  - anger: 0.364628
  - joy: 0.352684

### Observations

- The empirical and semantic relation matrices have substantially different distributions.
- Empirical Jaccard relations are sparse because most GoEmotions examples contain only one annotated label.
- Semantic definition embeddings provide dense label-to-label information even when empirical co-occurrence is weak or absent.
- Several intuitively related label pairs are strong under both relation sources, including fear–nervousness and grief–sadness.
- Other relationships receive substantially different strengths from the two sources, indicating that the semantic matrix is not redundant with empirical co-occurrence.
- The moderate empirical–semantic correlation supports the use of a hybrid representation rather than either relation source alone.
- The hybrid matrix produces interpretable high-scoring relationships and preserves several known semantically close emotion pairs.
- The current `alpha = 0.5` hybrid matrix is exploratory only. The final alpha value will be selected using the validation protocol defined in the methodology.
- The empirical and semantic matrices differ strongly in sparsity and scale before normalization, supporting the use of separate normalization before combination.
- The current min-max normalization behaves sensibly on the observed matrices, but alternative normalization strategies may still be considered later as robustness checks if needed.

### Conclusion

The first implementation of the proposed structured label representation behaves as intended.

Empirical co-occurrence and semantic definition similarity provide related but complementary information about the GoEmotions label space. Their moderate correlation and different score distributions support the motivation for combining them instead of relying on only one relation source.

The exploratory hybrid matrix yields interpretable relationships, including strong connections among several semantically related and previously observed confusable emotion pairs.

These results support proceeding to the next stage of the proposed method: constructing frequency-dependent tail-aware structural weights and integrating the resulting label structure into the training objective.

---

## Experiment 54 – Tail-aware structural rarity weights

**Date:** 2026-10-15

### Goal

Construct and inspect the frequency-dependent rarity weights used by the
proposed tail-aware structural regularization method.

The objective is to give rare emotion labels stronger access to structural
information without using the much more aggressive scaling produced by direct
inverse-frequency weighting.

### Setup

- Dataset: complete GoEmotions simplified training split
- Train size: 43,410 examples
- Structural label space: 27 non-neutral emotion labels
- Label frequency source: positive training-label counts
- Tail labels:
  - grief
  - pride
  - relief
  - nervousness
  - embarrassment
  - remorse
  - fear
  - desire

For each label `i`, the raw rarity weight was defined as:

`r_i = sqrt(n_max / n_i)`

where `n_i` is the positive training frequency of label `i` and `n_max` is the
largest positive frequency among the 27 structural emotion labels.

The weights were then normalized to have unit mean:

`r_i_normalized = r_i / mean(r)`

For comparison, direct inverse-frequency weighting was also calculated:

`r_i_inverse = n_max / n_i`

followed by the same mean normalization.

### Results

The mean of the normalized square-root rarity weights was:

`1.0000`

confirming that the weighting redistributes structural emphasis without
increasing the average weight.

Normalized square-root rarity weights:

| Label | Train count | Normalized weight | Tail |
|---|---:|---:|---|
| grief | 77 | 2.9922 | yes |
| pride | 111 | 2.4921 | yes |
| relief | 153 | 2.1227 | yes |
| nervousness | 164 | 2.0503 | yes |
| embarrassment | 303 | 1.5084 | yes |
| remorse | 545 | 1.1247 | yes |
| fear | 596 | 1.0755 | yes |
| desire | 641 | 1.0371 | yes |
| disgust | 793 | 0.9324 | no |
| excitement | 853 | 0.8990 | no |
| surprise | 1060 | 0.8065 | no |
| caring | 1087 | 0.7964 | no |
| realization | 1110 | 0.7881 | no |
| disappointment | 1269 | 0.7371 | no |
| sadness | 1326 | 0.7210 | no |
| confusion | 1368 | 0.7099 | no |
| joy | 1452 | 0.6891 | no |
| anger | 1567 | 0.6633 | no |
| optimism | 1581 | 0.6603 | no |
| disapproval | 2022 | 0.5839 | no |
| love | 2086 | 0.5749 | no |
| curiosity | 2191 | 0.5609 | no |
| amusement | 2328 | 0.5442 | no |
| annoyance | 2470 | 0.5283 | no |
| gratitude | 2662 | 0.5089 | no |
| approval | 2939 | 0.4843 | no |
| admiration | 4130 | 0.4086 | no |

Group summary:

- Tail labels:
  - count: 8
  - mean normalized weight: 1.8004
  - minimum: 1.0371
  - maximum: 2.9922

- Non-tail labels:
  - count: 19
  - mean normalized weight: 0.6630
  - minimum: 0.4086
  - maximum: 0.9324

Comparison with direct inverse-frequency weighting:

- Maximum normalized square-root weight: 2.9922
- Maximum normalized inverse-frequency weight: 6.3003

For the rarest label, grief:

- square-root weight: 2.9922
- inverse-frequency weight: 6.3003

### Observations

- The square-root weighting produces the intended monotonic relationship
  between rarity and structural weight.
- The rarest labels receive substantially stronger structural emphasis, while
  frequent labels receive weights below the unit mean.
- The tail subset receives an average structural weight of approximately 1.8,
  compared with approximately 0.66 for non-tail labels.
- The weighting is continuous rather than binary: labels closer to the
  tail/non-tail boundary receive only modest additional weight.
- desire, the least rare member of the predefined tail set, receives a weight
  only slightly above 1.0, while grief receives approximately 3.0.
- This behavior is desirable because the method depends on actual training
  frequency rather than simply assigning all predefined tail labels the same
  additional weight.
- Direct inverse-frequency weighting is substantially more aggressive, with a
  maximum normalized weight above 6.3.
- The square-root transformation therefore provides a more conservative way
  to increase structural support for rare labels and reduces the risk that the
  rarest classes dominate the structural objective.
- The observed weight range appears sufficiently large to create meaningful
  frequency dependence without introducing extreme coefficients.

### Conclusion

The normalized square-root inverse-frequency weighting behaves as intended on
the full GoEmotions training distribution.

It gives substantially greater structural influence to the rarest emotion
labels while remaining considerably less aggressive than direct
inverse-frequency weighting.

The square-root rarity weighting is therefore retained as the primary
tail-aware weighting function for the proposed structural regularization
method.

The next step is to integrate these weights with the hybrid label-relation
matrix in the structural loss and verify the resulting loss numerically before
full model training.

---

## Experiment 55 – Feedback-driven redesign of the structured label method

**Date:** 2026-10-22

### Goal

Redesign the structured label method in response to the methodological concerns identified in supervisor feedback.

The main goals of this experiment were:

- replace the symmetric Jaccard-based empirical relation with a more tail-friendly directed relation;
- investigate rank-based normalization instead of min-max normalization;
- sparsify the hybrid label graph to reduce the risk of overly dense attractive regularization;
- implement an asymmetric structural loss using stop-gradient;
- verify that the asymmetric formulation produces genuinely directed label-to-label transfer.

### 1. Asymmetric empirical label structure

The previous empirical structure used Jaccard similarity:

`J(i,j) = |A_i ∩ A_j| / |A_i ∪ A_j|`

This is symmetric. It can also systematically weaken relations between rare and frequent labels because the union is dominated by the more frequent label.

The empirical relation was therefore reformulated as the conditional probability:

`P(j | i) = |A_i ∩ A_j| / |A_i|`

where `i` is interpreted as the target label and `j` as a potential source of structural information.

The relation is asymmetric:

`P(j | i) != P(i | j)`

The matrix was constructed over the 27 non-neutral GoEmotions labels.

Matrix checks:

- shape: `(27, 27)`
- minimum: `0.0`
- maximum: `0.285714`
- diagonal: `0`
- matrix construction checks passed

### Directed relation examples

Several previously identified tail/head pairs showed strong directional asymmetry:

| Relation | Conditional probability |
|---|---:|
| P(sadness \| grief) | 0.2857 |
| P(grief \| sadness) | 0.0166 |
| P(fear \| nervousness) | 0.2073 |
| P(nervousness \| fear) | 0.0570 |
| P(sadness \| remorse) | 0.1101 |
| P(remorse \| sadness) | 0.0452 |
| P(admiration \| pride) | 0.2072 |
| P(pride \| admiration) | 0.0056 |
| P(joy \| relief) | 0.0588 |
| P(relief \| joy) | 0.0062 |

The `grief -> sadness` relation is a particularly clear example. Approximately 28.6% of grief-labelled training examples also contain sadness. In the opposite direction, only approximately 1.7% of sadness examples contain grief.

This directional information was not represented by the previous symmetric Jaccard relation.

### 2. Tail-label empirical neighbours

The strongest outgoing empirical conditional relations for the predefined tail labels were:

#### grief

- sadness: 0.2857
- disappointment: 0.0519
- remorse: 0.0390
- caring: 0.0390
- annoyance: 0.0260

#### pride

- admiration: 0.2072
- optimism: 0.0901
- gratitude: 0.0721
- joy: 0.0541
- approval: 0.0450

#### relief

- gratitude: 0.0654
- joy: 0.0588
- optimism: 0.0458
- caring: 0.0392
- disapproval: 0.0261

#### nervousness

- fear: 0.2073
- sadness: 0.0549
- disappointment: 0.0427
- caring: 0.0244
- curiosity: 0.0183

#### embarrassment

- sadness: 0.0396
- curiosity: 0.0330
- disappointment: 0.0330
- realization: 0.0297
- annoyance: 0.0297

#### remorse

- sadness: 0.1101
- optimism: 0.0312
- gratitude: 0.0275
- disappointment: 0.0275
- caring: 0.0257

#### fear

- nervousness: 0.0570
- sadness: 0.0252
- admiration: 0.0235
- curiosity: 0.0185
- annoyance: 0.0185

#### desire

- optimism: 0.0998
- admiration: 0.0515
- love: 0.0421
- approval: 0.0281
- gratitude: 0.0203

### Observation

Several important rare labels have a substantially stronger relation to common labels when conditional probability is used instead of Jaccard.

Examples include:

- grief -> sadness
- pride -> admiration
- nervousness -> fear
- remorse -> sadness
- desire -> optimism

The empirical structure is still noisy for some very rare labels. For example, the top relations of embarrassment are relatively weak and less clearly interpretable. This supports retaining the semantic relation source rather than relying on empirical co-occurrence alone.

### 3. Rank-based normalization

The empirical and semantic relation matrices have very different raw distributions.

The previous method used independent min-max normalization. This is sensitive to extreme values and does not make the relative meaning of values from the two distributions directly comparable.

An exploratory percentile/rank normalization was therefore implemented.

Initial normalized ranges were:

- conditional empirical percentile range: `0.0060 – 1.0000`
- semantic percentile range: `0.0007 – 0.9993`

The non-zero lower bounds are caused by tied values under average-rank percentile normalization. This is particularly relevant for the empirical matrix because it contains many zero relations.

Therefore, the normalization implementation requires an additional constraint: raw zero empirical edges should remain exactly zero rather than receiving a small positive percentile value.

This zero-preserving rank normalization will be used in the next revision of the structure construction.

### 4. Sparse hybrid label graph

An exploratory hybrid structure was constructed by combining the percentile-normalized empirical and semantic relations with:

`alpha = 0.5`

This value remains exploratory and is not treated as an optimized hyperparameter.

To reduce the risk of a dense attractive graph pulling all classifier representations toward similar directions, row-wise top-k sparsification was applied.

Initial setting:

`k = 5`

For 27 structural labels, this produced:

- non-zero directed edges: `135`
- expected maximum: `27 * 5 = 135`

Each label therefore retained exactly five outgoing structural relations.

### Tail-label neighbours in the sparse hybrid graph

#### grief

- sadness: 0.9996
- disappointment: 0.9483
- remorse: 0.8830
- surprise: 0.7946
- desire: 0.7871

#### pride

- admiration: 0.9668
- gratitude: 0.9665
- joy: 0.9654
- optimism: 0.9533
- excitement: 0.8930

#### relief

- joy: 0.8869
- gratitude: 0.8185
- optimism: 0.7532
- love: 0.6384
- excitement: 0.6302

#### nervousness

- fear: 0.9975
- sadness: 0.8149
- anger: 0.7079
- disapproval: 0.6979
- embarrassment: 0.6687

#### embarrassment

- remorse: 0.8017
- fear: 0.7611
- anger: 0.6690
- disgust: 0.6687
- annoyance: 0.6491

#### remorse

- sadness: 0.9276
- disappointment: 0.7960
- gratitude: 0.7846
- annoyance: 0.7200
- embarrassment: 0.7044

#### fear

- nervousness: 0.9733
- surprise: 0.8363
- sadness: 0.7978
- disgust: 0.7657
- optimism: 0.7279

#### desire

- optimism: 0.9568
- love: 0.8991
- disappointment: 0.8634
- curiosity: 0.8163
- gratitude: 0.7800

### Observation

The sparse hybrid graph retained several intuitive and previously observed emotion relationships.

Examples include:

- grief -> sadness
- pride -> admiration
- relief -> joy
- nervousness -> fear
- embarrassment -> remorse
- remorse -> sadness
- fear -> nervousness
- desire -> optimism

The top-k formulation also limits the number of attractive relations per label. This directly reduces the risk identified in supervisor feedback that a dense positive semantic graph could encourage broad representation collapse.

The exact value of `k` is not yet considered final.

### 5. Asymmetric structural loss

The previous structural objective was symmetric. For a relation between labels `i` and `j`, both classifier weight vectors received gradients.

This does not implement the intended interpretation that a rare target label should receive structural support from a better-estimated source label.

An asymmetric formulation was therefore implemented using stop-gradient on the source classifier representation.

Conceptually, for a directed relation:

`tail target -> source label`

the target classifier weight is optimized toward the source representation, while the source representation is detached from this structural term.

The classification loss remains free to update all classifier weights normally.

### Gradient sanity check

A synthetic classifier weight matrix was initialized and a single directed structural edge was created:

`grief -> sadness`

Two structural losses were compared.

#### Symmetric cosine regularization

Both representations participate normally in gradient computation.

Results:

- grief gradient norm: `0.006352`
- sadness gradient norm: `0.006372`

Both endpoints received structural gradients.

#### Asymmetric stop-gradient regularization

The sadness source representation was detached.

Results:

- grief gradient norm: `0.006352`
- sadness gradient norm: `0.000000`

The gradient on grief was preserved, while the structural gradient on sadness was eliminated.

### Observation

The gradient test confirms the distinction between the two formulations.

Under symmetric regularization:

`grief <-> sadness`

Both representations are moved toward each other.

Under the asymmetric formulation:

`grief -> sadness`

The grief representation receives structural guidance from sadness, but sadness is not moved toward grief by this structural edge.

The identical grief gradient magnitude in the two tests also confirms that detaching the source does not remove the intended optimization signal from the target.

### Overall observations

The feedback-driven redesign changes several important properties of the original method.

1. **Empirical structure is now directional.**  
   Conditional probability preserves the asymmetry between rare and frequent labels that symmetric Jaccard similarity hides.

2. **The empirical relation is more compatible with tail-to-head transfer.**  
   Relations such as `grief -> sadness` and `pride -> admiration` become substantially more visible.

3. **The graph is sparse rather than fully connected.**  
   Top-k sparsification limits each label to a small number of structural neighbours and reduces the risk of representation collapse.

4. **The structural objective can be made directional.**  
   Stop-gradient ensures that a directed edge updates the target representation without moving the source representation through that structural term.

5. **Rank-based normalization is promising but requires careful zero handling.**  
   The first implementation exposed a tie-handling issue for zero empirical edges. Raw zero relations should remain zero in the final implementation.

6. **Semantic information remains useful.**  
   Conditional co-occurrence is more tail-friendly than Jaccard but remains noisy for labels with very few training examples. Combining it with semantic relations is therefore still motivated.

### Conclusion

The supervisor feedback identified several weaknesses in the first structured-label formulation. The initial redesign successfully addresses three major concerns.

First, asymmetric conditional probabilities provide a more appropriate empirical relation for rare labels than symmetric Jaccard similarity.

Second, top-k graph sparsification provides a simple mechanism for avoiding an almost fully connected attractive graph.

Third, the stop-gradient implementation successfully converts the structural objective from symmetric attraction into directed transfer. The gradient sanity check confirmed that the target label receives the structural gradient while the source label does not.

The resulting approach is therefore moving toward a sparse, asymmetric, tail-directed structural learning method.

Before full model training, the next steps are:

- finalize zero-preserving percentile normalization;
- integrate the previously defined frequency-dependent rarity weights into the asymmetric loss;
- verify the complete structural loss numerically on the full sparse graph;
- define the revised experimental matrix and fair tuning protocol;
- only then integrate the revised structural objective into DistilBERT training.

---

## Experiment 56 – Integrated tail-aware asymmetric structural loss sanity check

**Date:** 2026-10-22

### Goal

Integrate the revised components of the structured-label method and verify that the resulting structural objective is numerically well-defined before model training.

The experiment checks:

- zero-preserving percentile normalization;
- explicit separation of the 28-label classifier space and 27-label structural space;
- sparse directed hybrid structure;
- asymmetric source-detached structural transfer;
- frequency-dependent rarity weighting;
- numerical stability of the complete structural objective.

### 1. Zero-preserving percentile normalization

The initial percentile-normalization implementation assigned small positive percentile values to raw zero empirical relations because tied zero values received average ranks.

This was corrected by ranking only strictly positive off-diagonal relations. Raw zero empirical edges remain exactly zero.

Results:

- raw empirical zero edges: 86
- normalized empirical zero edges: 86
- all raw empirical zeros preserved: True
- positive empirical percentile range: 0.000813 – 1.000000
- positive semantic percentile range: 0.000713 – 0.999287
- empirical diagonal: 0
- semantic diagonal: 0

The hybrid graph was then reconstructed using the corrected normalized matrices.

With exploratory `alpha = 0.5` and row-wise `k = 5` sparsification:

- directed non-zero hybrid edges: 135
- expected directed edges: 135

### 2. Neutral-label handling

The classification and structural label spaces were explicitly separated.

Results:

- classifier labels: 28
- structural labels: 27
- neutral present in classifier space: True
- neutral present in structural space: False
- sparse hybrid structure shape: `(27, 27)`
- rarity-weight vector length: 27

All neutral-handling checks passed.

The classifier therefore retains the full GoEmotions output space, while structural regularization is applied only to the 27 emotion labels.

### 3. Integrated asymmetric structural objective

The revised structural loss combines:

- the sparse directed hybrid relation matrix;
- cosine-based structural distance;
- stop-gradient on source representations;
- frequency-dependent rarity weights;
- normalization by outgoing structural edge strength.

For a directed relation `i -> j`, classifier representation `i` is treated as the target. Representation `j` is used as a detached source representation.

The structural objective therefore changes the target through the structural term without propagating that structural gradient into the source.

### 4. Numerical sanity check

A random 27-label classifier weight matrix was used to test the complete objective before integration into DistilBERT.

Results:

- structural loss: 0.983116
- finite structural loss: True
- active structural rows: 27
- expected active rows: 27
- all per-label structural losses finite: True

Gradient checks:

- all gradients finite: True
- minimum classifier-weight gradient norm: 0.000753
- maximum classifier-weight gradient norm: 0.007225

No inactive structural rows, NaN values, infinite values, or zero-gradient failures were observed.

### 5. Tail-aware weighting behaviour

The average contributions of tail and non-tail labels were inspected separately.

| Group | Mean rarity weight | Mean raw structural loss | Mean weighted contribution |
|---|---:|---:|---:|
| Non-tail | 0.6630 | 0.9955 | 0.6598 |
| Tail | 1.8004 | 0.9661 | 1.7509 |

The raw structural mismatch was similar for the two groups under random initialization.

After rarity weighting, tail labels received substantially greater influence on the structural objective.

The average weighted structural contribution was approximately 2.65 times larger for tail labels than for non-tail labels in this sanity check.

This difference is produced by the intended frequency-dependent weighting rather than by a systematically larger raw structural mismatch for tail labels.

### 6. Tail-aware versus non-tail-aware objective

Using the same random classifier geometry and structural graph:

- non-tail-aware structural loss: 0.986762
- tail-aware structural loss: 0.983116

These scalar values are not interpreted as a performance comparison because the classifier weights are randomly initialized.

The purpose of this comparison is only to confirm that enabling rarity weighting changes the aggregation of otherwise identical per-label structural losses while remaining numerically stable.

### Observations

- Zero empirical relations remain zero after the revised percentile normalization.
- Neutral is cleanly excluded from the structural objective while remaining a classifier output.
- Every structural label has five outgoing relations in the current sparse graph.
- The complete structural loss is finite and differentiable.
- All 27 target representations receive finite gradients.
- The previously verified source-side stop-gradient prevents structural gradients from propagating back through source representations.
- Frequency-dependent weighting substantially increases the relative contribution of rare labels without modifying their raw structural mismatch.
- Mean-normalized rarity weights preserve an approximately comparable overall regularization scale while redistributing emphasis toward rare labels.

### Conclusion

The revised structural objective passes the implementation-level sanity checks required before integration into the classifier training pipeline.

The method now combines a sparse directed hybrid label graph with asymmetric source-detached transfer and frequency-dependent tail weighting. Neutral is explicitly excluded from structural regularization, and zero empirical relations remain zero after normalization.

The implementation is numerically stable on the complete 27-label structural graph.

The next methodology tasks are to define collapse diagnostics and control structures, establish a fair hyperparameter-tuning protocol, redesign the experimental matrix, and specify the statistical evaluation procedure before full model training.

---

## Experiment 57 – Structural control matrices

**Date:** 2026-10-22

### Goal

Construct control label-relation matrices for later training experiments.

The purpose of these controls is to determine whether improvements from structural regularization are caused by meaningful emotion-label structure rather than by generic regularization or graph connectivity alone.

Two primary controls were constructed:

1. a randomly permuted version of the real sparse hybrid structure;
2. a uniform-weight version using the same edge locations as the real sparse hybrid structure.

A dense uniform graph was also constructed as an optional diagnostic control.

### 1. Real sparse hybrid structure

The reference structure was the revised sparse hybrid graph produced by the previous experiments.

Properties:

- structural labels: 27
- outgoing edges per label: 5
- directed non-zero edges: 135
- density: 0.192308
- mean positive edge weight: 0.808651
- standard deviation of positive weights: 0.116486
- minimum positive weight: 0.384669
- maximum positive weight: 0.999643

### 2. Permuted-structure control

A fixed random label permutation was generated using seed 42.

The same permutation was applied to both axes of the structural matrix. This preserves the graph topology and complete edge-weight distribution while assigning the relations to different emotion labels.

Checks:

- real non-zero edges: 135
- permuted non-zero edges: 135
- real total edge-weight sum: 109.167836
- permuted total edge-weight sum: 109.167836
- sorted positive edge weights identical: True

The complete positive-weight distribution therefore remains unchanged.

Graph summary:

| Graph | Edges | Density | Mean weight | Std. weight | Min weight | Max weight |
|---|---:|---:|---:|---:|---:|---:|
| Real hybrid top-5 | 135 | 0.192308 | 0.808651 | 0.116486 | 0.384669 | 0.999643 |
| Permuted | 135 | 0.192308 | 0.808651 | 0.116486 | 0.384669 | 0.999643 |

Example permuted neighbours illustrate that the original semantic interpretation is no longer preserved.

Examples:

- grief -> surprise, confusion, realization, desire, fear
- nervousness -> amusement, curiosity, optimism, love, grief
- fear -> confusion, approval, sadness, desire, grief
- desire -> approval, confusion, grief, realization, caring

The permuted structure therefore provides a control with the same numerical edge distribution but intentionally incorrect label associations.

### 3. Uniform same-edge control

A second control retained exactly the same sparsity pattern as the real hybrid graph but replaced every positive relation weight with 1.

Checks:

- non-zero edges: 135
- unique positive weight: 1.0
- sparsity pattern identical to real graph: True

Graph summary:

| Graph | Edges | Density | Mean weight | Std. weight | Min weight | Max weight |
|---|---:|---:|---:|---:|---:|---:|
| Uniform same-edge | 135 | 0.192308 | 1.000000 | 0.000000 | 1.000000 | 1.000000 |

This control preserves which labels are connected while removing information encoded in the relative edge strengths.

It can therefore test whether weighted structural information provides additional value beyond graph connectivity alone.

### 4. Optional dense uniform control

A fully connected directed uniform graph was also constructed.

Properties:

- labels: 27
- diagonal: 0
- directed non-zero edges: 702
- expected edges: `27 * 26 = 702`

This graph is retained as an optional diagnostic control.

Unlike the primary controls, it does not preserve the sparsity of the proposed method. Results obtained with this graph would therefore combine the effects of uniform relations and substantially increased graph density.

### 5. Structural-loss sanity check

The real and control structures were evaluated using the same randomly initialized classifier geometry and the same tail-aware asymmetric structural loss.

Results:

| Graph | Structural loss | Active rows | Finite loss | Finite gradients | Mean gradient norm | Max gradient norm |
|---|---:|---:|---|---|---:|---:|
| Real hybrid top-5 | 0.983116 | 27 | True | True | 0.002099 | 0.007225 |
| Permuted | 0.974110 | 27 | True | True | 0.002134 | 0.007105 |
| Uniform same-edge | 0.981982 | 27 | True | True | 0.002097 | 0.007153 |

All three structures are numerically valid for later training experiments.

The absolute loss values are not interpreted as a comparison of structure quality because the classifier weights are randomly initialized.

### Observations

- The permuted control exactly preserves edge count, density, total edge weight, and the complete positive edge-weight distribution of the real graph.
- Label semantics are intentionally destroyed by the permutation.
- The uniform same-edge control exactly preserves graph connectivity while removing relative edge-strength information.
- Both controls are compatible with the proposed tail-aware asymmetric structural loss.
- All 27 structural rows remain active under all primary control conditions.
- Gradient magnitudes are of similar scale across the three graph variants.
- The dense uniform graph is available as an additional diagnostic but should not be treated as an equally controlled comparison because its sparsity differs substantially.

### Experimental interpretation

Future training comparisons can separate several explanations for a possible performance improvement.

If:

`real structure > permuted structure`

this supports the hypothesis that meaningful label associations matter.

If:

`real weighted structure > uniform same-edge structure`

this supports the hypothesis that relation strengths provide useful information beyond connectivity alone.

If the controls perform similarly to the real structure, then improvements may be caused primarily by generic structural regularization rather than by the proposed empirical-semantic label representation.

### Conclusion

The primary structural controls required for later ablation experiments have been successfully constructed and validated.

The real, permuted, and uniform same-edge graphs provide controlled comparisons for testing whether meaningful emotion-label structure and weighted relation strengths contribute to performance.

These controls will be included in the revised experimental design.

---

## Methodology decision – Fair tuning and revised experimental design

**Date:** 2026-10-22

### Motivation

Supervisor feedback identified two related weaknesses in the original experimental plan:

1. the proposed method had a larger validation-tuning budget than the baseline models;
2. the experiment matrix did not cleanly isolate the effects of structural learning, tail-aware weighting, and imbalance-aware classification.

The experimental protocol was redesigned to address both concerns.

### Fair tuning protocol

The main methodology choices will be specified before final model comparison rather than exhaustively selected using validation Tail Macro-F1.

The following choices are fixed across the main experiments:

- base encoder: DistilBERT;
- common optimization and training settings;
- structural graph sparsity: `k = 5`;
- empirical relation: directed conditional probability `P(j | i)`;
- zero-preserving percentile normalization;
- square-root inverse-frequency rarity weighting;
- source-detached asymmetric structural loss;
- primary hybrid coefficient: `alpha = 0.5`.

The values `alpha = 0` and `alpha = 1` will be used as source-ablation conditions rather than as validation-selected alternatives.

The structural-loss coefficient will use a small predefined development grid:

`beta ∈ {0.01, 0.1, 1.0}`

Beta will be selected once on a designated structured development configuration and then fixed for the remaining structured experiments.

Decision-threshold tuning will use the same predefined global threshold grid and the same validation-selection rule for every model.

This design reduces the number of validation-selected degrees of freedom available only to the proposed method.

### Revised main experiment matrix

The main experiments follow a two-factor design.

Classification objective:

- BCE
- Distribution-Balanced Loss

Structural treatment:

- no structural regularization;
- hybrid structural regularization without rarity weighting;
- hybrid structural regularization with tail-aware rarity weighting.

This produces six main conditions:

| ID | Classification objective | Structure | Tail-aware weighting |
|---|---|---|---|
| E0 | BCE | none | – |
| E1 | BCE | hybrid | no |
| E2 | BCE | hybrid | yes |
| E3 | DB Loss | none | – |
| E4 | DB Loss | hybrid | no |
| E5 | DB Loss | hybrid | yes |

Key comparisons:

- E1 vs E0: effect of structural learning under BCE;
- E2 vs E1: incremental effect of tail-aware weighting under BCE;
- E3 vs E0: effect of imbalance-aware classification;
- E4 vs E3: effect of structural learning under DB Loss;
- E5 vs E4: incremental effect of tail-aware weighting under DB Loss;
- E5 vs E2: interaction between imbalance-aware classification and the proposed structural method.

### Structure-source ablation

The contribution of empirical and semantic relations will be tested separately under a fixed structured configuration.

| ID | Structural source |
|---|---|
| A0 | empirical only (`alpha = 1`) |
| A1 | semantic only (`alpha = 0`) |
| A2 | hybrid (`alpha = 0.5`) |

The hybrid condition can reuse the corresponding main experiment result and therefore does not require a duplicate training run.

### Structural controls

The following graph controls will be compared under an otherwise identical structured configuration:

| ID | Structural graph |
|---|---|
| C0 | real sparse hybrid graph |
| C1 | randomly permuted graph |
| C2 | uniform-weight graph with identical edge locations |

The real graph can reuse the corresponding main experiment result.

The controls test whether performance improvements depend on meaningful label structure rather than generic sparse regularization.

### Training-budget strategy

Development experiments may initially use a single seed for implementation validation and configuration screening.

Repeated-seed evaluation will be reserved for the final principal comparisons rather than applied to every exploratory ablation.

This avoids multiplying every diagnostic configuration by the full repeated-run budget while still allowing robust final statistical evaluation.

### Conclusion

The revised design removes redundancies from the original experiment matrix and provides direct comparisons for the individual contributions of imbalance-aware classification, structural learning, and tail-aware weighting.

The tuning protocol also reduces the proposed method's validation advantage by fixing most methodological choices in advance and limiting validation-based structural hyperparameter selection.

---

## Methodology note – Tail-label split robustness and statistical evaluation

**Date:** 2026-10-22

### Motivation

Supervisor feedback highlighted that several rare GoEmotions labels contain very few positive validation and test examples. This can make Tail Macro-F1 highly sensitive to individual predictions.

The official GoEmotions split was therefore inspected before finalizing the statistical evaluation protocol.

### Official split

The official simplified GoEmotions splits contain:

- train: 43,410 examples
- validation: 5,426 examples
- test: 5,427 examples

This corresponds approximately to an 80/10/10 split.

Tail-label positive counts are:

| Label | Train | Validation | Test | Total |
|---|---:|---:|---:|---:|
| grief | 77 | 13 | 6 | 96 |
| pride | 111 | 15 | 16 | 142 |
| relief | 153 | 18 | 11 | 182 |
| nervousness | 164 | 21 | 23 | 208 |
| embarrassment | 303 | 35 | 37 | 375 |
| remorse | 545 | 68 | 56 | 669 |
| fear | 596 | 90 | 78 | 764 |
| desire | 641 | 77 | 83 | 801 |

The official split approximately preserves the global split proportions. However, the smallest classes still contain very few test positives.

The clearest examples are:

- grief: 6 test positives
- relief: 11 test positives
- pride: 16 test positives

For grief, only 6.25% of all positive examples occur in the test split instead of the approximately 10% expected from the global split ratio.

### Interpretation

No large part of the dataset is unused. The official train, validation, and test sets together cover the complete simplified dataset used in the experiments.

The problem is instead statistical instability.

For labels such as grief, changing the prediction outcome of only one or two test examples can substantially alter the label-level F1 score. Tail Macro-F1 can therefore vary noticeably because of the particular allocation of rare positive examples.

### Revised evaluation strategy

The official GoEmotions split will remain the primary benchmark. This preserves comparability with previous work.

Final principal models will be evaluated using five fixed random seeds. Results will be reported as mean and standard deviation.

The main reported metrics will include:

- Tail Macro-F1
- Micro-F1
- Macro-F1
- Tail Macro Average Precision
- Macro-MCC

Paired bootstrap resampling will be used to quantify uncertainty in the differences between principal models.

Planned bootstrap protocol:

- 10,000 bootstrap resamples
- resampling unit: complete test example
- identical sampled indices for both models in each paired comparison
- 95% percentile confidence intervals

Bootstrap samples in which a required tail label has no positive example will not be treated as having zero F1. Such samples will be rejected and resampled.

Primary paired comparisons will include:

- proposed BCE model vs BCE baseline
- proposed DB-Loss model vs DB-Loss baseline
- proposed DB-Loss model vs proposed BCE model

### Iterative-stratified robustness evaluation

The official split alone may not provide sufficient evidence that rare-label improvements are stable across different allocations of the small tail classes.

A secondary robustness analysis will therefore use repeated multi-label iterative-stratified splits.

The complete simplified dataset will be repartitioned several times using approximately:

- 80% training
- 10% validation
- 10% test

The splitting procedure will attempt to preserve the frequency of every label across the three subsets simultaneously.

This is particularly important for the rare emotion labels.

Five independently seeded iterative-stratified splits are planned for the robustness analysis.

These splits will not replace the official benchmark and will not be used for additional hyperparameter tuning. Hyperparameters selected using the main development protocol will remain fixed.

The purpose of the repeated splits is only to test whether the conclusions remain stable when rare examples are distributed more evenly across training, validation, and test sets.

### Cross-validation decision

Full nested or 10-fold cross-validation was considered but is not included in the primary AI Lab protocol.

Transformer fine-tuning combined with multiple models, seeds, and hyperparameter choices would make full cross-validation computationally expensive.

Repeated iterative-stratified splits provide a more practical robustness test for the specific concern in this project: instability caused by the allocation of rare multi-label examples.

More extensive cross-validation can be considered later for the thesis or a publication-oriented extension.

### Conclusion

The official GoEmotions split is suitable as the primary benchmark but contains very small test counts for some rare labels.

The final evaluation will therefore combine:

1. the official benchmark split;
2. repeated-seed evaluation;
3. paired bootstrap confidence intervals;
4. repeated iterative-stratified robustness splits.

This provides stronger evidence than relying on a single Tail Macro-F1 value from the official test set.

---

## Experiment 58 – Per-label threshold calibration baseline

**Date:** 2026-10-26

### Goal

Test whether the poor performance of rare emotion labels can be substantially improved through label-specific decision calibration without changing or retraining the underlying BCE classifier.

This experiment addresses the possibility that part of the long-tail performance gap is caused by label-specific prediction bias rather than inadequate learned representations.

### Setup

The existing full-data DistilBERT + BCE baseline was reused without additional training.

Validation and test probabilities were generated from the same trained classifier.

A separate decision threshold was optimized for every label using validation predictions.

Instead of using a coarse fixed threshold grid, the candidate thresholds were taken from the actual validation precision--recall curve for each label.

For each label \(i\), the threshold maximizing validation F1 was selected.

The selected thresholds were then applied unchanged to the test set.

No test information was used during threshold selection.

### Selected tail-label thresholds

| Label | Threshold | Validation F1 |
|---|---:|---:|
| grief | 0.0100 | 0.0541 |
| pride | 0.0322 | 0.7200 |
| relief | 0.0184 | 0.1639 |
| nervousness | 0.1191 | 0.4242 |
| embarrassment | 0.1243 | 0.5672 |
| remorse | 0.2530 | 0.7547 |
| fear | 0.1156 | 0.6596 |
| desire | 0.4747 | 0.5378 |

The large variation in selected thresholds indicates substantial label-specific calibration differences.

### Test results

The per-label calibrated BCE model achieved:

- Micro-F1: **0.5949**
- Macro-F1: **0.4972**
- Tail Macro-F1: **0.4089**
- Tail Macro-Precision: **0.4677**
- Tail Macro-Recall: **0.4482**
- Tail Macro-AP: **0.3777**

For comparison, the same BCE model with the previously selected global threshold of 0.15 achieved:

- Micro-F1: 0.5739
- Macro-F1: 0.4626
- Tail Macro-F1: 0.3212

Thus, label-specific calibration improved Tail Macro-F1 by approximately:

\[
0.4089 - 0.3212 = 0.0877.
\]

This corresponds to an approximate 27\% relative increase in Tail Macro-F1 without retraining the classifier.

### Tail-label test results

| Label | Threshold | Precision | Recall | F1 | AP |
|---|---:|---:|---:|---:|---:|
| grief | 0.0100 | 0.0000 | 0.0000 | 0.0000 | 0.1018 |
| pride | 0.0322 | 0.7500 | 0.3750 | 0.5000 | 0.3602 |
| relief | 0.0184 | 0.2222 | 0.7273 | 0.3404 | 0.3096 |
| nervousness | 0.1191 | 0.4615 | 0.2609 | 0.3333 | 0.2424 |
| embarrassment | 0.1243 | 0.6000 | 0.4054 | 0.4839 | 0.3517 |
| remorse | 0.2530 | 0.5287 | 0.8214 | 0.6434 | 0.5952 |
| fear | 0.1156 | 0.4914 | 0.7308 | 0.5876 | 0.6930 |
| desire | 0.4747 | 0.6875 | 0.2651 | 0.3826 | 0.4594 |

### Observations

Per-label threshold calibration substantially improves both overall and rare-label performance.

The result shows that a significant part of the apparent long-tail problem in the plain BCE classifier is related to label-specific decision calibration.

The largest conceptual change is that rare labels often require substantially lower decision thresholds than frequent labels.

Relief is a particularly clear example. A coarse minimum threshold of 0.05 produced zero test F1, while validation-optimal thresholding selected approximately 0.018 and produced a test F1 of 0.3404.

However, calibration alone does not solve all rare-label failures.

Grief remains at zero test F1 despite a very low selected threshold. Its Tail AP is also low, indicating that its problem cannot be explained purely by the final decision threshold.

Tail Macro-AP remains unchanged by threshold optimization because the underlying probability ranking is unchanged. It therefore provides an important threshold-independent metric for evaluating the proposed structural method.

### Conclusion

Per-label calibration is a strong and necessary baseline.

The proposed structured model should therefore not be considered successful merely because it outperforms the original global-threshold BCE Tail Macro-F1 of 0.3212.

A stronger comparison is the calibrated BCE result of approximately:

\[
F1_{\mathrm{tail}} = 0.4089.
\]

Threshold-independent Tail Macro Average Precision should also be monitored to determine whether structural learning improves the underlying ranking of rare labels rather than only changing decision calibration.

The very small validation counts of the rarest labels may make individually optimized thresholds unstable. This further motivates the planned repeated iterative-stratified robustness evaluation.

---

## Experiment 59 – Distribution-Balanced Loss baseline

**Date:** 2026-10-26

### Goal

Evaluate Distribution-Balanced Loss as a strong imbalance-aware baseline for rare-emotion recognition in the full 28-label multi-label GoEmotions setting.

The purpose of this experiment is to determine whether an imbalance-aware objective can improve rare-label recognition beyond the plain BCE baseline while preserving overall classification performance.

### Setup

The same DistilBERT architecture and training configuration as the plain BCE baseline were used.

The only main change was the classification objective.

Distribution-Balanced Loss was implemented as a standalone PyTorch module following the rebalanced, negative-tolerant formulation and the COCO-style configuration:

- reweighting: rebalance
- focal balance parameter: 2.0
- focal gamma: 2.0
- negative scale: 2.0
- initial bias factor: 0.05
- mapping parameters:
  - alpha = 0.1
  - beta = 10.0
  - gamma = 0.2

No oversampling was used, so the training data and sampling procedure remained identical to the BCE baseline.

Training configuration:

- DistilBERT
- learning rate: \(2\times10^{-5}\)
- batch size: 16
- evaluation batch size: 32
- epochs: 3
- weight decay: 0.01
- best checkpoint selected by validation loss

The best checkpoint was obtained after epoch 2.

### Implementation sanity checks

Before full training, the DB Loss implementation was checked on a real GoEmotions batch.

Results:

- logits shape: \(16\times28\)
- labels shape: \(16\times28\)
- loss was finite
- backward propagation completed successfully
- all existing gradients were finite
- 104 model parameters received gradients

The integrated Trainer sanity check also produced a finite initial DB loss.

### Training

Validation losses:

| Epoch | Training Loss | Validation Loss |
|---|---:|---:|
| 1 | 0.028815 | 0.026872 |
| 2 | 0.025357 | **0.026085** |
| 3 | 0.022608 | 0.026306 |

The epoch-2 checkpoint was selected.

### Global-threshold evaluation

A global threshold was selected on the validation set using Macro-F1, following the same procedure as the BCE baseline.

The selected threshold was:

\[
t = 0.45
\]

Test performance:

- Micro-F1: **0.5926**
- Macro-F1: **0.5294**
- Tail Macro-F1: **0.5005**
- Tail Macro-Precision: **0.6047**
- Tail Macro-Recall: **0.5005**
- Macro-MCC: **0.5178**
- Tail Macro-AP: **0.4490**

For comparison, the plain BCE model with its validation-selected global threshold achieved:

- Micro-F1: 0.5739
- Macro-F1: 0.4626
- Tail Macro-F1: 0.3212
- Macro-MCC: 0.4504
- Tail Macro-AP: 0.3777

DB Loss therefore improved both overall and rare-label performance.

### Per-label calibration

The same exact validation-based per-label threshold calibration used for the BCE baseline was also applied to DB Loss.

Results:

- Micro-F1: **0.6049**
- Macro-F1: **0.5128**
- Tail Macro-F1: **0.4519**
- Tail Macro-Precision: **0.5889**
- Tail Macro-Recall: **0.4355**
- Macro-MCC: **0.5066**
- Tail Macro-AP: **0.4490**

Unlike the BCE baseline, per-label thresholding did not improve Tail Macro-F1 or Macro-MCC relative to the global-threshold DB configuration.

This suggests that individually optimized thresholds may overfit the validation set for very rare labels, where only a small number of positive examples are available.

### Tail-label calibrated results

| Label | Test F1 | Test AP |
|---|---:|---:|
| grief | 0.2857 | 0.3568 |
| pride | 0.4800 | 0.3399 |
| relief | 0.2500 | 0.3522 |
| nervousness | 0.2424 | 0.2761 |
| embarrassment | 0.5000 | 0.4223 |
| remorse | 0.6950 | 0.6063 |
| fear | 0.6489 | 0.7291 |
| desire | 0.5132 | 0.5093 |

The improvement in grief is particularly notable. The BCE baseline produced zero test F1 for grief even after calibration, whereas DB Loss produced non-zero F1 and substantially higher AP.

### Comparison with calibration-only improvement

The calibrated BCE baseline achieved a Tail Macro-F1 of 0.4089.

DB Loss with a single global threshold achieved:

\[
F1_{\text{tail}} = 0.5005
\]

This indicates that the DB Loss improvement cannot be explained solely by threshold calibration.

Tail Macro-AP also increased from:

\[
0.3777 \rightarrow 0.4490
\]

Because average precision is threshold-independent, this provides evidence that DB Loss improves the underlying ranking of rare-label predictions rather than merely changing the final decision boundary.

### Conclusion

Distribution-Balanced Loss is a substantially stronger imbalance-aware baseline than both the plain BCE model and the earlier oversampling + weighting baseline.

It improves rare-label performance without producing the large Micro-F1 degradation observed in the earlier OW experiment.

The strongest current baseline is therefore:

\[
\text{DistilBERT + DB Loss + global threshold } 0.45
\]

with:

- Micro-F1 = 0.5926
- Macro-F1 = 0.5294
- Tail Macro-F1 = 0.5005
- Tail Macro-AP = 0.4490
- Macro-MCC = 0.5178

This establishes a significantly stronger target for the proposed structured label-learning method.

The next step is to integrate the revised hybrid structural regularization into training and evaluate:

- E1: BCE + structure
- E2: BCE + structure + tail weighting

followed by the corresponding DB Loss variants E4 and E5.

---

## Experiment 60 – BCE with hybrid structural regularization without tail weighting

**Date:** 2026-11-06

### Goal

Evaluate whether the revised hybrid label-structure regularization improves classification performance when added to the plain BCE baseline **without tail-aware rarity weighting**.

This experiment corresponds to configuration:

\[
E1 = \text{BCE} + \text{hybrid structure}
\]

and is intended to isolate the effect of structural regularization from the proposed tail-aware weighting mechanism.

### Setup

The same full 28-label multi-label GoEmotions setup and DistilBERT training configuration as the E0 BCE baseline were used.

Training configuration:

- model: DistilBERT
- training examples: 43,410
- validation examples: 5,426
- test examples: 5,427
- learning rate: \(2\times10^{-5}\)
- batch size: 16
- evaluation batch size: 32
- epochs: 3
- weight decay: 0.01
- checkpoint selection: lowest validation loss
- classification objective: BCEWithLogitsLoss

Structural configuration:

- structural label space: 27 non-neutral emotion labels
- neutral excluded from structural regularization
- empirical structure: directed \(P(j|i)\)
- semantic structure: MPNet embeddings of GoEmotions label definitions
- normalization: zero-preserving percentile normalization
- hybrid coefficient: \(\alpha = 0.5\)
- graph sparsification: row-wise top-5
- number of directed structural edges: 135
- structural gradient direction:
  - target label receives gradients
  - source label is detached
- tail weighting: disabled
- structural label weights: uniform
- development structural coefficient: \(\beta = 0.1\)

The total training objective was:

\[
L = L_{\mathrm{BCE}} + \beta L_{\mathrm{structure}}
\]

### Pre-training sanity check

A real training batch was used to validate the integrated structural trainer.

Results:

- total loss: 0.792358
- BCE loss: 0.691626
- structural loss: 1.007317
- \(\beta L_{\mathrm{structure}}\): 0.100732
- structural/BCE contribution ratio: 0.145645
- total loss finite: yes
- all gradients finite: yes
- classifier gradient finite: yes
- parameters receiving gradients: 104

The structural component therefore contributed approximately 14.6% of the BCE loss magnitude at \(\beta=0.1\), indicating a meaningful but non-dominating regularization strength.

### Training

Training completed successfully for three epochs.

| Epoch | Training Loss | Validation Loss |
|---|---:|---:|
| 1 | 0.139517 | 0.132531 |
| 2 | 0.109554 | 0.112122 |
| 3 | 0.097287 | **0.108575** |

Validation loss decreased throughout training, and the epoch-3 checkpoint was selected as the best model.

### Global threshold selection

The global decision threshold was selected on the validation set by maximizing Macro-F1.

The best threshold was:

\[
t = 0.25
\]

Validation performance at this threshold:

- Micro-F1: 0.604576
- Macro-F1: 0.462338
- Tail Macro-Precision: 0.333996
- Tail Macro-Recall: 0.267610
- Tail Macro-F1: 0.289153

### Test results

Using the validation-selected global threshold \(t=0.25\):

- Micro-F1: **0.603851**
- Macro-F1: **0.454799**
- Tail Macro-Precision: **0.310782**
- Tail Macro-Recall: **0.257637**
- Tail Macro-F1: **0.255537**
- Tail Macro-AP: **0.349262**
- Macro-MCC: **0.441854**

### Tail-label results

| Label | Precision | Recall | F1 | AP | Test positives |
|---|---:|---:|---:|---:|---:|
| grief | 0.000000 | 0.000000 | 0.000000 | 0.013256 | 6 |
| pride | 0.000000 | 0.000000 | 0.000000 | 0.336370 | 16 |
| relief | 0.000000 | 0.000000 | 0.000000 | 0.136692 | 11 |
| nervousness | 0.000000 | 0.000000 | 0.000000 | 0.225305 | 23 |
| embarrassment | 0.750000 | 0.162162 | 0.266667 | 0.348902 | 37 |
| remorse | 0.550000 | 0.785714 | 0.647059 | 0.600288 | 56 |
| fear | 0.576087 | 0.679487 | 0.623529 | 0.673074 | 78 |
| desire | 0.610169 | 0.433735 | 0.507042 | 0.460207 | 83 |

The four rarest labels, grief, pride, relief, and nervousness, received zero test F1 under the selected global threshold.

### Comparison with E0 BCE baseline

| Metric | E0 BCE | E1 BCE + Structure | Delta |
|---|---:|---:|---:|
| Micro-F1 | 0.573941 | **0.603851** | **+0.029910** |
| Macro-F1 | 0.462648 | 0.454799 | -0.007849 |
| Tail Macro-F1 | 0.321204 | 0.255537 | **-0.065667** |
| Tail Macro-AP | 0.377700 | 0.349262 | **-0.028438** |
| Macro-MCC | 0.450400 | 0.441854 | -0.008546 |

### Observations

The structural regularization produced a clear improvement in Micro-F1, increasing it by approximately 0.03 absolute compared with E0.

However, this improvement did not extend to rare-label recognition.

Tail Macro-F1 decreased from 0.3212 to 0.2555, and Tail Macro-AP decreased from 0.3777 to 0.3493.

The decrease in Tail Macro-AP is especially important because average precision is threshold-independent. Therefore, the rare-label degradation cannot be explained only by the selected global threshold.

The result suggests that non-tail-aware structural regularization primarily benefits overall or more frequent-label prediction while failing to provide sufficient support for the rarest emotion labels.

This is also visible at label level, where grief, pride, relief, and nervousness all achieved zero test F1.

### Conclusion

Hybrid structural regularization alone does **not** improve rare-emotion recognition.

E1 improves overall Micro-F1 substantially, but rare-label performance deteriorates both in threshold-dependent Tail Macro-F1 and threshold-independent Tail Macro-AP.

This provides evidence that explicit frequency-dependent weighting is necessary if structural transfer is intended specifically to support rare labels.

The next experiment is therefore:

\[
E2 = \text{BCE} + \text{hybrid structure} + \text{tail-aware weighting}
\]

using the same structural graph and training configuration while enabling the pre-defined rarity weights.

---

## Experiment 61 – Tail-aware hybrid structural regularization with BCE

**Date:** 2026-11-06

### Goal

Evaluate the full tail-aware structural formulation under BCE by adding the pre-defined rarity weights to the hybrid structural regularizer.

This experiment corresponds to:

\[
E2 = \text{BCE} + \text{hybrid structure} + \text{tail-aware weighting}
\]

The comparison with E1 isolates the effect of frequency-dependent structural weighting.

### Setup

The training and structural configuration were identical to E1 except that the uniform structural label weights were replaced by the pre-defined rarity weights:

\[
r_i =
\frac{\sqrt{n_{\max}/n_i}}
{\operatorname{mean}_j \sqrt{n_{\max}/n_j}}
\]

The structural configuration therefore remained:

- 27 non-neutral structural labels
- directed empirical relation \(P(j|i)\)
- MPNet semantic similarity
- zero-preserving percentile normalization
- hybrid coefficient \(\alpha=0.5\)
- row-wise top-5 sparsification
- 135 directed edges
- asymmetric target/source gradient handling
- target classifier vector receives gradients
- source classifier vector is detached
- development structural coefficient \(\beta=0.1\)

The only E1-to-E2 change was enabling rarity-based structural label weighting.

### Training

Training completed successfully for three epochs.

| Epoch | Training Loss | Validation Loss |
|---|---:|---:|
| 1 | 0.141091 | 0.134028 |
| 2 | 0.110558 | 0.113191 |
| 3 | 0.098184 | **0.109641** |

Validation loss decreased throughout training, and the epoch-3 checkpoint was selected.

### Global threshold selection

The global threshold was selected on the validation set by maximizing Macro-F1.

The selected threshold was:

\[
t=0.20
\]

Validation performance at this threshold:

- Micro-F1: 0.596355
- Macro-F1: 0.460892
- Tail Macro-Precision: 0.318583
- Tail Macro-Recall: 0.285030
- Tail Macro-F1: 0.292607

### Test results

Using the validation-selected threshold:

- Micro-F1: **0.593089**
- Macro-F1: **0.450545**
- Tail Macro-Precision: **0.300906**
- Tail Macro-Recall: **0.269825**
- Tail Macro-F1: **0.255860**
- Tail Macro-AP: **0.320529**
- Macro-MCC: **0.437648**

### Tail-label results

| Label | Precision | Recall | F1 | AP | Test positives |
|---|---:|---:|---:|---:|---:|
| grief | 0.000000 | 0.000000 | 0.000000 | 0.011450 | 6 |
| pride | 0.000000 | 0.000000 | 0.000000 | 0.221460 | 16 |
| relief | 0.000000 | 0.000000 | 0.000000 | 0.053181 | 11 |
| nervousness | 0.000000 | 0.000000 | 0.000000 | 0.191496 | 23 |
| embarrassment | 0.750000 | 0.162162 | 0.266667 | 0.348587 | 37 |
| remorse | 0.541176 | 0.821429 | 0.652482 | 0.600351 | 56 |
| fear | 0.533981 | 0.705128 | 0.607735 | 0.676436 | 78 |
| desire | 0.502090 | 0.469880 | 0.485535 | 0.461270 | 83 |

The four rarest labels again achieved zero test F1.

### E1 vs E2

| Metric | E1 | E2 | Delta |
|---|---:|---:|---:|
| Micro-F1 | 0.603851 | 0.593089 | -0.010762 |
| Macro-F1 | 0.454799 | 0.450545 | -0.004254 |
| Tail Macro-F1 | 0.255537 | 0.255860 | +0.000323 |
| Tail Macro-AP | 0.349262 | 0.320529 | -0.028733 |
| Macro-MCC | 0.441854 | 0.437648 | -0.004206 |

At \(\beta=0.1\), rarity weighting produced essentially no change in Tail Macro-F1 and reduced Tail Macro-AP.

### E0 vs E2

Relative to the plain BCE baseline:

- Micro-F1: +0.019148
- Macro-F1: -0.012103
- Tail Macro-F1: -0.065344
- Tail Macro-AP: -0.057171
- Macro-MCC: -0.012752

### Observations

At the current development setting \(\beta=0.1\), adding rarity weighting does not recover the rare-label degradation observed in E1.

The near-zero change in Tail Macro-F1 indicates that the frequency-dependent weighting has little beneficial effect at this structural strength. More importantly, Tail Macro-AP decreases further, suggesting that the issue cannot be explained purely by threshold calibration.

The result should not yet be interpreted as evidence against the tail-aware formulation itself because \(\beta=0.1\) is only one of the pre-specified development values.

### Conclusion

For the current \(\beta=0.1\) configuration:

\[
E2_{\beta=0.1}
\]

does not improve rare-label recognition over either E1 or the E0 BCE baseline.

The next step is to complete the pre-specified structural-strength development grid:

\[
\beta \in \{0.01, 0.1, 1.0\}.
\]

The value of \(\beta\) will be selected using **validation Macro-F1 only**, with the same validation global-threshold search procedure used for the main experiments. Test-set performance will not be used to choose \(\beta\).

After selection, the chosen \(\beta\) will be frozen for subsequent structured experiments.

---

## Experiment 62 – Structural-strength selection and finalized BCE structured comparison

**Date:** 2026-11-12

### Goal

Complete the predefined structural-strength development procedure and obtain a fair comparison between the BCE baseline and the two BCE-based structured configurations using the same selected structural coefficient.

The compared configurations are:

- E0: BCE baseline
- E1: BCE + hybrid structural regularization without tail-aware weighting
- E2: BCE + hybrid structural regularization with tail-aware rarity weighting

Earlier E1 and E2 development runs used `beta = 0.1`. According to the predefined methodology, `beta` must be selected once and then fixed across the remaining structured experiments.

### Structural-strength selection

The predefined development grid was:

`beta ∈ {0.01, 0.1, 1.0}`

The E2 configuration was used for the development sweep.

Validation results:

| beta | Threshold | Micro-F1 | Macro-F1 | Tail Macro-F1 |
|---:|---:|---:|---:|---:|
| 0.01 | 0.15 | 0.579163 | **0.475873** | **0.375468** |
| 0.10 | 0.20 | **0.596355** | 0.460892 | 0.292608 |
| 1.00 | 0.15 | 0.562812 | 0.384648 | 0.149448 |

The smallest structural coefficient produced the strongest balanced validation result.

The selected value was therefore:

`beta = 0.01`

This value is fixed for the remaining structured experiments.

### Final E1 run with beta = 0.01

Because the earlier E1 development result used `beta = 0.1`, E1 was retrained using the selected `beta = 0.01` value to make the E1–E2 comparison fair.

Training results:

| Epoch | Training Loss | Validation Loss |
|---:|---:|---:|
| 1 | 0.100867 | 0.096120 |
| 2 | 0.087305 | 0.090071 |
| 3 | 0.077947 | **0.089771** |

The epoch-3 checkpoint was selected.

The validation-selected global threshold was:

`t = 0.20`

Validation results:

- Micro-F1: 0.597794
- Macro-F1: 0.477785
- Tail Macro-F1: 0.342361
- Tail Macro-AP: 0.438260
- Macro-MCC: 0.470709

Final E1 test results:

- Micro-F1: **0.597116**
- Macro-F1: **0.471985**
- Tail Macro-F1: **0.318030**
- Tail Macro-Precision: **0.356801**
- Tail Macro-Recall: **0.325438**
- Tail Macro-AP: **0.395912**
- Macro-MCC: **0.458333**

### Final E2 result with beta = 0.01

The validation-selected global threshold for E2 was:

`t = 0.15`

Validation results:

- Micro-F1: 0.579163
- Macro-F1: 0.475873
- Tail Macro-F1: 0.375468
- Tail Macro-AP: 0.429649
- Macro-MCC: 0.467976

Final E2 test results:

- Micro-F1: **0.577928**
- Macro-F1: **0.471162**
- Tail Macro-F1: **0.347194**
- Tail Macro-Precision: **0.415316**
- Tail Macro-Recall: **0.362162**
- Tail Macro-AP: **0.376111**
- Macro-MCC: **0.463034**

### Final E0–E1–E2 comparison

| Metric | E0 BCE | E1 BCE + Structure | E2 BCE + Structure + Tail Weighting |
|---|---:|---:|---:|
| Micro-F1 | 0.573941 | **0.597116** | 0.577928 |
| Macro-F1 | 0.462648 | **0.471985** | 0.471162 |
| Tail Macro-F1 | 0.321204 | 0.318030 | **0.347194** |
| Tail Macro-AP | 0.377700 | **0.395912** | 0.376111 |
| Macro-MCC | 0.450400 | 0.458333 | **0.463034** |

### Delta summary

E1 relative to E0:

- Micro-F1: +0.023171
- Macro-F1: +0.009337
- Tail Macro-F1: -0.003174
- Tail Macro-AP: +0.018212
- Macro-MCC: +0.007933

E2 relative to E1:

- Micro-F1: -0.019188
- Macro-F1: -0.000823
- Tail Macro-F1: +0.029164
- Tail Macro-AP: -0.019801
- Macro-MCC: +0.004700

E2 relative to E0:

- Micro-F1: +0.003987
- Macro-F1: +0.008514
- Tail Macro-F1: +0.025990
- Tail Macro-AP: -0.001589
- Macro-MCC: +0.012634

### Tail-label results for E2

| Label | Precision | Recall | F1 | AP | Test positives |
|---|---:|---:|---:|---:|---:|
| grief | 0.000000 | 0.000000 | 0.000000 | 0.078828 | 6 |
| pride | 0.666667 | 0.125000 | 0.210526 | 0.352527 | 16 |
| relief | 0.000000 | 0.000000 | 0.000000 | 0.103994 | 11 |
| nervousness | 0.400000 | 0.173913 | 0.242424 | 0.281027 | 23 |
| embarrassment | 0.681818 | 0.405405 | 0.508475 | 0.357074 | 37 |
| remorse | 0.555556 | 0.892857 | 0.684932 | 0.638018 | 56 |
| fear | 0.512605 | 0.782051 | 0.619289 | 0.724080 | 78 |
| desire | 0.505882 | 0.518072 | 0.511905 | 0.473340 | 83 |

### Observations

Reducing `beta` from 0.1 to 0.01 substantially changed the behavior of the structured models. The earlier degradation observed with stronger structural regularization was therefore at least partly caused by excessive structural strength.

E1 improves overall classification performance relative to E0. Micro-F1 increases from 0.5739 to 0.5971, Macro-F1 from 0.4626 to 0.4720, and Tail Macro-AP from 0.3777 to 0.3959.

However, E1 does not improve thresholded rare-label F1. Tail Macro-F1 remains approximately unchanged, decreasing slightly from 0.3212 to 0.3180.

Adding tail-aware rarity weighting in E2 changes the trade-off. Relative to E1, Tail Macro-F1 increases from 0.3180 to 0.3472, while Micro-F1 decreases from 0.5971 to 0.5779.

Importantly, the increase in Tail Macro-F1 is not accompanied by an increase in Tail Macro-AP. Tail Macro-AP decreases from 0.3959 in E1 to 0.3761 in E2.

This suggests that, in the current BCE setting, tail-aware structural weighting improves threshold-dependent rare-label performance but does not improve the underlying rare-label ranking quality.

Compared with E0, E2 improves Tail Macro-F1 from 0.3212 to 0.3472 and Macro-MCC from 0.4504 to 0.4630, while Tail Macro-AP remains essentially unchanged.

The label-level results remain heterogeneous. E2 produces non-zero F1 for pride, while grief and relief remain at zero F1. The less extreme tail labels, especially remorse, fear, desire, and embarrassment, remain substantially easier.

### Conclusion

The predefined structural-strength development procedure selected `beta = 0.01`.

This value is now fixed for all remaining structured experiments.

Under BCE, non-tail-aware structural regularization improves overall classification performance and threshold-independent tail ranking, but does not improve Tail Macro-F1.

Tail-aware structural weighting increases Tail Macro-F1 relative to both E1 and the plain BCE baseline, but this improvement is not accompanied by a corresponding increase in Tail Macro-AP.

The proposed structural method therefore shows a measurable but mixed effect under BCE.

The next main experiments are:

- E4: Distribution-Balanced Loss + hybrid structure
- E5: Distribution-Balanced Loss + hybrid structure + tail-aware weighting

Both will use the fixed structural coefficient:

`beta = 0.01`

---

## Experiment 63 – Distribution-Balanced Loss with structured regularization

**Date:** 2026-11-13

### Goal

Evaluate whether the selected hybrid structural regularization can improve the strong Distribution-Balanced Loss baseline.

The compared configurations are:

- E3: Distribution-Balanced Loss baseline
- E4: Distribution-Balanced Loss + hybrid structural regularization
- E5: Distribution-Balanced Loss + hybrid structural regularization + tail-aware rarity weighting

The structural coefficient was fixed to the previously selected value:

`beta = 0.01`

No additional beta tuning was performed.

To ensure a fair comparison between E4 and E5, all random number generators were reset to the same fixed seed immediately before model initialization.

### E4 – DB Loss + hybrid structure

E4 uses the same Distribution-Balanced Loss objective as E3 and adds hybrid structural regularization without tail-aware weighting.

The validation-selected global threshold was:

`t = 0.45`

Validation results:

- Micro-F1: 0.597847
- Macro-F1: 0.529006
- Tail Macro-F1: 0.518521
- Tail Macro-AP: 0.516955
- Macro-MCC: 0.517078

Final test results:

- Micro-F1: **0.597898**
- Macro-F1: **0.510455**
- Tail Macro-F1: **0.436097**
- Tail Macro-Precision: **0.473677**
- Tail Macro-Recall: **0.447712**
- Tail Macro-AP: **0.438419**
- Macro-MCC: **0.496859**

Tail-label test results:

| Label | Precision | Recall | F1 | AP | Test positives |
|---|---:|---:|---:|---:|---:|
| grief | 0.333333 | 0.166667 | 0.222222 | 0.298381 | 6 |
| pride | 0.600000 | 0.375000 | 0.461538 | 0.366243 | 16 |
| relief | 0.333333 | 0.090909 | 0.142857 | 0.354616 | 11 |
| nervousness | 0.321429 | 0.391304 | 0.352941 | 0.295689 | 23 |
| embarrassment | 0.592593 | 0.432432 | 0.500000 | 0.378091 | 37 |
| remorse | 0.563218 | 0.875000 | 0.685315 | 0.590292 | 56 |
| fear | 0.513043 | 0.756410 | 0.611399 | 0.717330 | 78 |
| desire | 0.532468 | 0.493976 | 0.512500 | 0.506709 | 83 |

### E5 – DB Loss + hybrid structure + tail-aware weighting

E5 uses the same configuration as E4, but replaces uniform structural label weights with the predefined frequency-dependent rarity weights.

The validation-selected global threshold was again:

`t = 0.45`

Validation results:

- Micro-F1: 0.597324
- Macro-F1: 0.519743
- Tail Macro-F1: 0.485704
- Tail Macro-AP: 0.515209
- Macro-MCC: 0.508241

Final test results:

- Micro-F1: **0.596898**
- Macro-F1: **0.512975**
- Tail Macro-F1: **0.450753**
- Tail Macro-Precision: **0.568213**
- Tail Macro-Recall: **0.451451**
- Tail Macro-AP: **0.442479**
- Macro-MCC: **0.503335**

Tail-label test results:

| Label | Precision | Recall | F1 | AP | Test positives |
|---|---:|---:|---:|---:|---:|
| grief | 1.000000 | 0.166667 | 0.285714 | 0.307100 | 6 |
| pride | 0.666667 | 0.375000 | 0.461538 | 0.378844 | 16 |
| relief | 0.333333 | 0.090909 | 0.142857 | 0.361262 | 11 |
| nervousness | 0.346154 | 0.391304 | 0.367347 | 0.289948 | 23 |
| embarrassment | 0.640000 | 0.432432 | 0.516129 | 0.375806 | 37 |
| remorse | 0.574713 | 0.892857 | 0.699301 | 0.598395 | 56 |
| fear | 0.513043 | 0.756410 | 0.611399 | 0.720416 | 78 |
| desire | 0.538462 | 0.506024 | 0.521739 | 0.508061 | 83 |

### Final E3–E4–E5 comparison

| Metric | E3 DB Loss | E4 DB + Structure | E5 DB + Structure + Tail Weighting |
|---|---:|---:|---:|
| Micro-F1 | 0.592629 | **0.597898** | 0.596898 |
| Macro-F1 | **0.529382** | 0.510455 | 0.512975 |
| Tail Macro-F1 | **0.500520** | 0.436097 | 0.450753 |
| Tail Macro-AP | **0.449000** | 0.438419 | 0.442479 |
| Macro-MCC | **0.517800** | 0.496859 | 0.503335 |

### Delta summary

E4 relative to E3:

- Micro-F1: +0.005269
- Macro-F1: -0.018927
- Tail Macro-F1: -0.064423
- Tail Macro-AP: -0.010581
- Macro-MCC: -0.020941

E5 relative to E4:

- Micro-F1: -0.001000
- Macro-F1: +0.002520
- Tail Macro-F1: +0.014657
- Tail Macro-AP: +0.004060
- Macro-MCC: +0.006475

E5 relative to E3:

- Micro-F1: +0.004269
- Macro-F1: -0.016407
- Tail Macro-F1: -0.049767
- Tail Macro-AP: -0.006521
- Macro-MCC: -0.014465

### Observations

Adding hybrid structural regularization to Distribution-Balanced Loss does not improve the main rare-label metrics.

E4 slightly improves Micro-F1 relative to E3, from 0.5926 to 0.5979, but Macro-F1 decreases from 0.5294 to 0.5105 and Tail Macro-F1 decreases substantially from 0.5005 to 0.4361.

Tail Macro-AP also decreases from 0.4490 to 0.4384, indicating that this degradation cannot be explained only by the selected prediction threshold.

Adding tail-aware rarity weighting in E5 partially recovers the degradation introduced by E4. Relative to E4:

- Tail Macro-F1 increases from 0.4361 to 0.4508;
- Tail Macro-AP increases from 0.4384 to 0.4425;
- Macro-MCC increases from 0.4969 to 0.5033.

However, E5 still does not reach the E3 Distribution-Balanced Loss baseline on Macro-F1, Tail Macro-F1, Tail Macro-AP, or Macro-MCC.

At label level, E5 produces non-zero F1 for all eight tail labels, including grief, pride, relief, and nervousness. Nevertheless, the aggregate rare-label performance remains below E3.

### Conclusion

The single-seed E3–E5 comparison indicates that Distribution-Balanced Loss is already a strong imbalance-aware objective and does not benefit from the current form of additional structural regularization.

The tail-aware weighting mechanism improves E5 relative to non-tail-aware E4 on the main rare-label metrics, but it does not recover the performance of the unstructured E3 baseline.

Together with the BCE experiments, the results suggest that the effect of structural regularization depends strongly on the underlying classification objective.

Under BCE, structured learning produced measurable improvements in some overall and rare-label metrics.

Under Distribution-Balanced Loss, the same structural mechanism does not provide additional benefit and instead introduces a trade-off between slightly higher Micro-F1 and lower balanced rare-label performance.

The main E0–E5 single-seed experiment matrix is now complete.

The next stage will evaluate the robustness and source of these effects through repeated-seed evaluation and the planned structural ablation/control experiments.

---

## Experiment 64 – Structure-source ablation and structural-control evaluation

**Date:** 2026-11-19

### Goal

Evaluate which component of the proposed structural representation contributes to performance and test whether the observed structured-learning effect depends on meaningful emotion-label relations rather than generic sparse regularization.

Two experiment groups were evaluated:

1. **Structure-source ablation**
   - A0: empirical-only structure
   - A1: semantic-only structure
   - A2: hybrid empirical + semantic structure

2. **Structural controls**
   - C0: real hybrid graph
   - C1: randomly permuted hybrid graph
   - C2: uniform-weight graph with the same edge locations as the real graph

The hybrid A2 condition is identical to the real C0 condition and therefore reuses the finalized E2 result.

All newly trained conditions used:

- classifier: DistilBERT
- classification loss: BCEWithLogitsLoss
- structural coefficient: `beta = 0.01`
- tail-aware frequency-dependent rarity weighting
- asymmetric source-detached structural loss
- 27 non-neutral structural labels
- row-wise top-5 graph
- 135 directed structural edges
- random seed: 42
- global threshold selected on validation data using Macro-F1
- final evaluation on the official test split

### Structural graph reconstruction

The previously saved structural assets were used to reconstruct the empirical-only, semantic-only, hybrid, permuted, and uniform graph variants.

The reconstructed hybrid graph was verified against the graph previously used in the main E1/E2/E4/E5 experiments.

Checks:

- stored hybrid edges: 135
- reconstructed hybrid edges: 135
- exact equality: `True`
- maximum absolute difference: `0.0`

This confirms that the ablation and control graphs were generated using the same structural construction procedure as the main hybrid configuration.

Mean positive edge weights:

| Graph | Directed edges | Mean positive weight |
|---|---:|---:|
| A0 empirical-only | 135 | 0.875351 |
| A1 semantic-only | 135 | 0.858958 |
| A2 / C0 real hybrid | 135 | 0.808651 |
| C1 permuted hybrid | 135 | 0.808651 |
| C2 uniform same-edge | 135 | 1.000000 |

The permuted graph preserves the edge count and complete weight distribution of the real hybrid graph while assigning the relations to different emotion labels.

The uniform same-edge graph preserves the real hybrid sparsity pattern but replaces all active edge weights with 1.

---

### A0 – Empirical-only structure

A0 uses only the normalized directed empirical conditional-probability structure.

The validation-selected threshold was:

`t = 0.15`

Validation results:

- Micro-F1: 0.581029
- Macro-F1: 0.486168
- Tail Macro-F1: 0.401450
- Tail Macro-AP: 0.428651
- Macro-MCC: 0.477723

Final test results:

- Micro-F1: **0.575958**
- Macro-F1: **0.466360**
- Tail Macro-F1: **0.333679**
- Tail Macro-Precision: **0.391184**
- Tail Macro-Recall: **0.350967**
- Tail Macro-AP: **0.394449**
- Macro-MCC: **0.457256**

Tail-label test results:

| Label | Precision | Recall | F1 | AP | Test positives |
|---|---:|---:|---:|---:|---:|
| grief | 0.000000 | 0.000000 | 0.000000 | 0.019129 | 6 |
| pride | 0.500000 | 0.062500 | 0.111111 | 0.388090 | 16 |
| relief | 0.000000 | 0.000000 | 0.000000 | 0.331331 | 11 |
| nervousness | 0.500000 | 0.260870 | 0.342857 | 0.290910 | 23 |
| embarrassment | 0.608696 | 0.378378 | 0.466667 | 0.368416 | 37 |
| remorse | 0.545455 | 0.857143 | 0.666667 | 0.592041 | 56 |
| fear | 0.463415 | 0.730769 | 0.567164 | 0.700420 | 78 |
| desire | 0.511905 | 0.518072 | 0.514970 | 0.465254 | 83 |

---

### A1 – Semantic-only structure

A1 uses only the normalized semantic relation matrix derived from frozen MPNet embeddings of the GoEmotions label definitions.

The validation-selected threshold was:

`t = 0.15`

Validation results:

- Micro-F1: 0.581522
- Macro-F1: 0.481056
- Tail Macro-F1: 0.381331
- Tail Macro-AP: 0.438592
- Macro-MCC: 0.474294

Final test results:

- Micro-F1: **0.576296**
- Macro-F1: **0.465543**
- Tail Macro-F1: **0.331490**
- Tail Macro-Precision: **0.399823**
- Tail Macro-Recall: **0.347037**
- Tail Macro-AP: **0.395447**
- Macro-MCC: **0.457106**

Tail-label test results:

| Label | Precision | Recall | F1 | AP | Test positives |
|---|---:|---:|---:|---:|---:|
| grief | 0.000000 | 0.000000 | 0.000000 | 0.012643 | 6 |
| pride | 0.500000 | 0.062500 | 0.111111 | 0.383252 | 16 |
| relief | 0.000000 | 0.000000 | 0.000000 | 0.348922 | 11 |
| nervousness | 0.555556 | 0.217391 | 0.312500 | 0.288742 | 23 |
| embarrassment | 0.608696 | 0.378378 | 0.466667 | 0.372298 | 37 |
| remorse | 0.527473 | 0.857143 | 0.653061 | 0.590454 | 56 |
| fear | 0.483051 | 0.730769 | 0.581633 | 0.700633 | 78 |
| desire | 0.523810 | 0.530120 | 0.526946 | 0.466631 | 83 |

---

### A2 / C0 – Real hybrid structure

The hybrid structure uses equal contribution from the independently normalized empirical and semantic relation sources.

This condition reuses the finalized E2 result.

Final test results:

- threshold: 0.15
- Micro-F1: **0.577928**
- Macro-F1: **0.471162**
- Tail Macro-F1: **0.347194**
- Tail Macro-AP: **0.376111**
- Macro-MCC: **0.463034**

---

### C1 – Permuted hybrid structure

C1 preserves the real hybrid graph's edge count and weight distribution but randomly reassigns the relations to different emotion labels.

The validation-selected threshold was:

`t = 0.15`

Validation results:

- Micro-F1: 0.581429
- Macro-F1: 0.477889
- Tail Macro-F1: 0.372941
- Tail Macro-AP: 0.429700
- Macro-MCC: 0.471699

Final test results:

- Micro-F1: **0.576897**
- Macro-F1: **0.468938**
- Tail Macro-F1: **0.341508**
- Tail Macro-Precision: **0.402803**
- Tail Macro-Recall: **0.356401**
- Tail Macro-AP: **0.399621**
- Macro-MCC: **0.459916**

Tail-label test results:

| Label | Precision | Recall | F1 | AP | Test positives |
|---|---:|---:|---:|---:|---:|
| grief | 0.000000 | 0.000000 | 0.000000 | 0.010391 | 6 |
| pride | 0.500000 | 0.062500 | 0.111111 | 0.390903 | 16 |
| relief | 0.000000 | 0.000000 | 0.000000 | 0.377463 | 11 |
| nervousness | 0.583333 | 0.304348 | 0.400000 | 0.286204 | 23 |
| embarrassment | 0.608696 | 0.378378 | 0.466667 | 0.364579 | 37 |
| remorse | 0.533333 | 0.857143 | 0.657534 | 0.603926 | 56 |
| fear | 0.478992 | 0.730769 | 0.578680 | 0.695891 | 78 |
| desire | 0.518072 | 0.518072 | 0.518072 | 0.467606 | 83 |

---

### C2 – Uniform same-edge structure

C2 preserves the real hybrid graph's edge locations while replacing all active relation weights with 1.

The validation-selected threshold was:

`t = 0.15`

Validation results:

- Micro-F1: 0.580997
- Macro-F1: 0.479434
- Tail Macro-F1: 0.380080
- Tail Macro-AP: 0.437269
- Macro-MCC: 0.472255

Final test results:

- Micro-F1: **0.576085**
- Macro-F1: **0.466860**
- Tail Macro-F1: **0.336096**
- Tail Macro-Precision: **0.460850**
- Tail Macro-Recall: **0.349461**
- Tail Macro-AP: **0.392786**
- Macro-MCC: **0.460396**

Tail-label test results:

| Label | Precision | Recall | F1 | AP | Test positives |
|---|---:|---:|---:|---:|---:|
| grief | 0.000000 | 0.000000 | 0.000000 | 0.020110 | 6 |
| pride | 1.000000 | 0.062500 | 0.117647 | 0.380584 | 16 |
| relief | 0.000000 | 0.000000 | 0.000000 | 0.323218 | 11 |
| nervousness | 0.545455 | 0.260870 | 0.352941 | 0.285674 | 23 |
| embarrassment | 0.608696 | 0.378378 | 0.466667 | 0.360870 | 37 |
| remorse | 0.545455 | 0.857143 | 0.666667 | 0.595989 | 56 |
| fear | 0.475000 | 0.730769 | 0.575758 | 0.704015 | 78 |
| desire | 0.512195 | 0.506024 | 0.509091 | 0.471831 | 83 |

---

### Combined comparison

| Configuration | Micro-F1 | Macro-F1 | Tail Macro-F1 | Tail Macro-AP | Macro-MCC |
|---|---:|---:|---:|---:|---:|
| A0 empirical-only | 0.575958 | 0.466360 | 0.333679 | 0.394449 | 0.457256 |
| A1 semantic-only | 0.576296 | 0.465543 | 0.331490 | 0.395447 | 0.457106 |
| **A2 / C0 real hybrid** | **0.577928** | **0.471162** | **0.347194** | 0.376111 | **0.463034** |
| C1 permuted | 0.576897 | 0.468938 | 0.341508 | **0.399621** | 0.459916 |
| C2 uniform same-edge | 0.576085 | 0.466860 | 0.336096 | 0.392786 | 0.460396 |

### Delta relative to real hybrid A2 / C0

A0 relative to A2 / C0:

- Micro-F1: -0.001971
- Macro-F1: -0.004802
- Tail Macro-F1: -0.013514
- Tail Macro-AP: +0.018338
- Macro-MCC: -0.005777

A1 relative to A2 / C0:

- Micro-F1: -0.001632
- Macro-F1: -0.005619
- Tail Macro-F1: -0.015704
- Tail Macro-AP: +0.019336
- Macro-MCC: -0.005927

C1 relative to A2 / C0:

- Micro-F1: -0.001032
- Macro-F1: -0.002224
- Tail Macro-F1: -0.005686
- Tail Macro-AP: +0.023509
- Macro-MCC: -0.003118

C2 relative to A2 / C0:

- Micro-F1: -0.001844
- Macro-F1: -0.004302
- Tail Macro-F1: -0.011098
- Tail Macro-AP: +0.016675
- Macro-MCC: -0.002638

### Observations

The real hybrid structure achieves the strongest thresholded test performance among the five structural variants.

It produces the highest:

- Micro-F1
- Macro-F1
- Tail Macro-F1
- Macro-MCC

The source-ablation comparison shows that neither empirical-only nor semantic-only structure matches the hybrid configuration on Tail Macro-F1.

Tail Macro-F1:

- empirical-only: 0.3337
- semantic-only: 0.3315
- hybrid: 0.3472

This provides preliminary evidence that combining empirical and semantic relation sources is more useful than either source alone for thresholded rare-label classification.

However, this pattern does not appear in Tail Macro-AP.

Both single-source variants achieve higher Tail Macro-AP than the hybrid model:

- empirical-only: 0.3944
- semantic-only: 0.3954
- hybrid: 0.3761

Therefore, the hybrid advantage in Tail Macro-F1 cannot currently be interpreted as an improvement in threshold-independent rare-label ranking quality.

The control experiments provide a similarly mixed result.

The real hybrid graph outperforms both the permuted and uniform controls in Tail Macro-F1:

- real hybrid: 0.3472
- permuted: 0.3415
- uniform: 0.3361

However, the differences are small.

The permuted graph also achieves the highest Tail Macro-AP of all evaluated structural variants:

`0.3996`

This means that the current single-seed evidence does not establish that meaningful emotion-label associations improve rare-label ranking quality.

The difference between the real and permuted structures in Tail Macro-F1 is only approximately:

`0.0057`

which may plausibly fall within ordinary training-seed variability.

### Conclusion

The single-seed structure-source and structural-control experiments provide partial but not conclusive support for the proposed hybrid structure.

The hybrid empirical-semantic graph performs best on the main thresholded metrics, including the primary Tail Macro-F1 measure.

Both empirical-only and semantic-only variants perform worse than the hybrid model on Tail Macro-F1, suggesting that the two structural information sources may provide complementary value.

The real hybrid graph also outperforms the permuted and uniform structural controls on Tail Macro-F1.

However, these advantages are small, and they are not reproduced in the threshold-independent Tail Macro-AP metric.

In fact, the permuted control achieves the strongest Tail Macro-AP.

Therefore, the current results should not be interpreted as strong evidence that meaningful emotion-label structure itself is responsible for the observed gains.

The small differences between the real and control structures make repeated-seed evaluation especially important.

The next step is to perform repeated evaluation of the principal configurations using the predefined fixed seeds, followed by paired uncertainty analysis.

---

## Experiment 65 – Repeated-seed comparison and final test evaluation

**Date:** 2026-11-27

### Setup

The six predefined configurations (E0–E5) were evaluated using five seeds (42, 7, 99, 123, and 1234), for a total of 30 completed runs. Each run used three training epochs. Checkpoints and global thresholds were selected using validation Tail Macro-F1.

The final test evaluation used the saved checkpoints and validation-selected thresholds. No model or threshold selection was performed on the test set. Test probabilities and metrics were computed on CPU and saved to the CPU-specific output directory.

### Validation Tail Macro-F1

Values are mean ± sample standard deviation across five seeds.

| Configuration | Tail Macro-F1 |
|---|---:|
| E0 | 0.382366 ± 0.021554 |
| E1 | 0.374415 ± 0.025559 |
| E2 | 0.372055 ± 0.028401 |
| E3 | 0.492397 ± 0.018545 |
| E4 | 0.487491 ± 0.018097 |
| E5 | 0.481010 ± 0.016533 |

### Test results

Values are mean ± sample standard deviation across five seeds.

| Configuration | Tail Macro-F1 | Micro-F1 | Macro-F1 | Macro-AP | Tail Macro-AP | Macro-MCC |
|---|---:|---:|---:|---:|---:|---:|
| E0 | 0.3485 ± 0.0266 | 0.5474 ± 0.0160 | 0.4542 ± 0.0070 | 0.4925 ± 0.0077 | 0.3621 ± 0.0218 | 0.4500 ± 0.0059 |
| E1 | 0.3281 ± 0.0246 | 0.5227 ± 0.0353 | 0.4354 ± 0.0240 | 0.4908 ± 0.0070 | 0.3569 ± 0.0199 | 0.4363 ± 0.0160 |
| E2 | 0.3297 ± 0.0223 | 0.5451 ± 0.0167 | 0.4480 ± 0.0122 | 0.4894 ± 0.0055 | 0.3521 ± 0.0150 | 0.4439 ± 0.0099 |
| E3 | 0.4619 ± 0.0274 | 0.6015 ± 0.0022 | 0.5181 ± 0.0070 | 0.5237 ± 0.0014 | 0.4383 ± 0.0053 | 0.5047 ± 0.0086 |
| E4 | 0.4694 ± 0.0334 | 0.5879 ± 0.0297 | 0.5136 ± 0.0209 | 0.5238 ± 0.0045 | 0.4390 ± 0.0158 | 0.5030 ± 0.0181 |
| E5 | 0.4374 ± 0.0117 | 0.5714 ± 0.0427 | 0.4960 ± 0.0226 | 0.5248 ± 0.0037 | 0.4425 ± 0.0133 | 0.4875 ± 0.0141 |

### Additional calibration control

For E0, applying per-label thresholds selected on the validation set resulted in a test Tail Macro-F1 mean of **0.3821**. These thresholds were fixed before test evaluation.

### Observations and limitations

E4 achieved the highest mean test Tail Macro-F1 (0.4694), while E3 had the highest mean Micro-F1 (0.6015) and Macro-F1 (0.5181). E5 had the highest mean Macro-AP (0.5248) and Tail Macro-AP (0.4425). Thus, no single configuration led on every metric.

The DB Loss configurations (E3–E5) had higher mean test Tail Macro-F1 than the BCE configurations (E0–E2). E4's Tail Macro-F1 advantage over E3 was small. The reported standard deviations describe variation across seeds; paired bootstrap confidence intervals were not computed in this evaluation.

---

## Documentation correction and current status – 2026-11-28

### Correction to the beta-selection metric

An earlier sentence in the Experiment 61 section says that beta would be selected using validation Macro-F1 only. That statement does not match the final locked protocol and should not be used to describe the completed experiments. The notebook and immutable beta-development/selection locks specify **validation Tail Macro-F1** for selecting beta, the best checkpoint, and the global threshold. The E5 development sweep used seed 2026 and candidates {0.01, 0.1, 1.0}; it selected beta = 0.01, which was then fixed for structured final runs. The test set was not used for this selection. The exact runtime and selection are recorded in the beta-development protocol lock and notebook.

### Current analysis status

- The six E0–E5 configurations completed five seeds each (30/30 runs).
- The official test-set evaluation of those saved checkpoints completed on CPU with validation-selected global thresholds. The E0 per-label-threshold control was also evaluated with thresholds chosen on validation.
- Run-level test summaries include per-label metrics. A descriptive per-label F1/AP summary across seeds was subsequently completed and is recorded in Experiment 67.
- The paired bootstrap was subsequently completed and is recorded in Experiment 66. Repeated-seed structure-source/control experiments and iterative-stratified split robustness remain pending. The Experiment 64 ablation/control results are single-seed exploratory evidence.

The current protocol/status addendum in `docs/current_protocol_status_addendum.md` gives the concise, reconciled account. This entry corrects the documentation only; it does not alter the locked protocol, training runs, or saved results.

---

## Experiment 66 – Paired bootstrap uncertainty analysis

**Date:** 2026-11-28

### Goal

Quantify uncertainty in the pre-registered paired test-set comparisons after the final E0–E5 evaluation, without changing any model, beta, checkpoint, or threshold.

### Procedure

- Resampling unit: complete test example.
- Resampling: 10,000 valid bootstrap samples drawn with replacement.
- Pairing: identical sampled test-example indices were used for the paired configurations and all five corresponding seeds.
- Invalid samples with no positive example for any predefined tail label were rejected and resampled.
- Metric: Tail Macro-F1, using the validation-selected global threshold saved for each run.
- Reported comparison statistic: mean of the five per-seed paired Tail Macro-F1 differences.
- Test probabilities were read from the saved CPU cache. No training, model inference, or test-based selection was performed.

### Results

| Pre-registered comparison (first minus second) | Mean difference in Tail Macro-F1 | 95% percentile CI |
|---|---:|---:|
| E2 − E0 | −0.0188 | [−0.0299, −0.0078] |
| E5 − E3 | −0.0246 | [−0.0500, +0.0021] |
| E5 − E2 | +0.1077 | [+0.0687, +0.1417] |

### Interpretation and limitations

The E2−E0 interval is below zero, while the E5−E2 interval is above zero. The E5−E3 interval includes zero, so this bootstrap analysis does not establish a clear difference between those two configurations at the 95% interval level. The point estimate for E5−E3 is negative.

These intervals quantify uncertainty from resampling test examples conditional on the five trained seeds. They do not include variation from training with different seeds; the across-seed standard deviations remain a separate description of that variation. The registered analysis does not compare E4 against E3.

The result files were saved as `paired_bootstrap_test_cpu.json` and `paired_bootstrap_test_cpu_samples.npz` under the experiment summaries directory.

At the time of this analysis, per-label test-result interpretation, repeated-seed structure-source/control evaluation, iterative-stratified split robustness, and paper/TDK integration remained. The per-label analysis was subsequently completed and is recorded in Experiment 67.

---

## Experiment 67 – Per-label test analysis

**Date:** 2026-11-28

### Goal

Inspect which emotion labels account for the aggregate test results and compare global validation thresholds with the E0 per-label-threshold calibration control.

### Procedure

- Read the saved CPU test-evaluation summary; no model inference or training was performed.
- Report per-label F1 and Average Precision as mean ± sample SD across the five fixed seeds.
- Apply E0 per-label thresholds chosen on validation to the saved E0 test probabilities. No thresholds were selected on test data.
- The heatmaps cover all 28 classifier labels; the tables below give exact values for the eight predefined tail labels.

### Tail-label F1 (mean ± sample SD)

| Label (test positives) | E0 | E1 | E2 | E3 | E4 | E5 |
|---|---:|---:|---:|---:|---:|---:|
| grief (6) | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.159 ± 0.147 | 0.205 ± 0.126 | 0.100 ± 0.149 |
| relief (11) | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.386 ± 0.108 | 0.432 ± 0.082 | 0.335 ± 0.127 |
| pride (16) | 0.263 ± 0.209 | 0.273 ± 0.239 | 0.191 ± 0.199 | 0.443 ± 0.031 | 0.447 ± 0.027 | 0.443 ± 0.057 |
| nervousness (23) | 0.308 ± 0.078 | 0.282 ± 0.038 | 0.265 ± 0.061 | 0.366 ± 0.046 | 0.365 ± 0.046 | 0.353 ± 0.051 |
| embarrassment (37) | 0.478 ± 0.035 | 0.418 ± 0.063 | 0.463 ± 0.051 | 0.495 ± 0.012 | 0.482 ± 0.046 | 0.469 ± 0.063 |
| remorse (56) | 0.663 ± 0.012 | 0.637 ± 0.041 | 0.654 ± 0.011 | 0.681 ± 0.012 | 0.677 ± 0.022 | 0.675 ± 0.021 |
| fear (78) | 0.564 ± 0.015 | 0.526 ± 0.043 | 0.550 ± 0.018 | 0.631 ± 0.013 | 0.622 ± 0.014 | 0.599 ± 0.040 |
| desire (83) | 0.512 ± 0.010 | 0.489 ± 0.040 | 0.515 ± 0.008 | 0.535 ± 0.019 | 0.527 ± 0.023 | 0.525 ± 0.029 |

### Tail-label Average Precision (mean ± sample SD)

| Label | E0 | E1 | E2 | E3 | E4 | E5 |
|---|---:|---:|---:|---:|---:|---:|
| grief | 0.021 ± 0.023 | 0.017 ± 0.014 | 0.016 ± 0.012 | 0.215 ± 0.082 | 0.228 ± 0.096 | 0.245 ± 0.097 |
| relief | 0.188 ± 0.116 | 0.167 ± 0.100 | 0.139 ± 0.059 | 0.397 ± 0.068 | 0.401 ± 0.077 | 0.406 ± 0.067 |
| pride | 0.352 ± 0.038 | 0.345 ± 0.044 | 0.342 ± 0.045 | 0.382 ± 0.025 | 0.388 ± 0.026 | 0.384 ± 0.014 |
| nervousness | 0.229 ± 0.034 | 0.225 ± 0.033 | 0.219 ± 0.024 | 0.277 ± 0.016 | 0.270 ± 0.010 | 0.269 ± 0.009 |
| embarrassment | 0.342 ± 0.021 | 0.342 ± 0.022 | 0.339 ± 0.021 | 0.408 ± 0.017 | 0.410 ± 0.022 | 0.409 ± 0.027 |
| remorse | 0.619 ± 0.024 | 0.612 ± 0.020 | 0.613 ± 0.017 | 0.612 ± 0.008 | 0.600 ± 0.019 | 0.610 ± 0.014 |
| fear | 0.688 ± 0.016 | 0.688 ± 0.016 | 0.689 ± 0.020 | 0.719 ± 0.008 | 0.719 ± 0.005 | 0.719 ± 0.007 |
| desire | 0.459 ± 0.013 | 0.459 ± 0.012 | 0.461 ± 0.011 | 0.497 ± 0.010 | 0.497 ± 0.011 | 0.497 ± 0.009 |

### E0 calibration control (per-label validation thresholds applied to test)

| Label | F1 mean ± sample SD | Change vs E0 global threshold |
|---|---:|---:|
| grief | 0.000 ± 0.000 | +0.000 |
| relief | 0.138 ± 0.055 | +0.138 |
| pride | 0.458 ± 0.062 | +0.195 |
| nervousness | 0.285 ± 0.063 | −0.024 |
| embarrassment | 0.390 ± 0.125 | −0.088 |
| remorse | 0.670 ± 0.011 | +0.007 |
| fear | 0.639 ± 0.032 | +0.075 |
| desire | 0.477 ± 0.043 | −0.035 |

The E0 calibration control increased aggregate test Tail Macro-F1 from 0.3485 with global thresholds to 0.3821 with per-label thresholds. The per-label effects are mixed: the largest improvements are for pride, relief, and fear; grief remains at zero, while nervousness, embarrassment, and desire decrease.

### Observations and limitations

The BCE configurations E0–E2 have zero mean F1 for grief and relief, whereas the DB Loss configurations E3–E5 produce non-zero mean F1 for both. E3 and E4 provide the strongest F1 results across the eight tail labels, with E4 highest on grief, relief, and pride, and E3 highest on nervousness, embarrassment, remorse, fear, and desire. E5 does not consistently improve per-label F1 over E3 or E4.

Average Precision is higher for the DB Loss configurations on most tail labels, especially grief and relief, but not uniformly; for example, E0 has the highest mean AP for remorse. The E0 per-label-threshold control helps some labels and harms others, so it is not a uniform substitute for improved label ranking or representation.

The smallest test supports (6 grief, 11 relief, and 16 pride positives) make the corresponding per-label estimates especially sensitive to individual examples. The reported SDs describe variation across the five seeds; no per-label confidence intervals were computed. These results are descriptive and should not be interpreted as separate significance tests for each label.

---

## Experiment 68 – Repeated-seed structure-source ablation and structural controls

**Date:** 2026-12-06

### Goal

Extend the single-seed graph comparison in Experiment 64 to five matched training seeds. Assess whether the hybrid graph improves validation Tail Macro-F1 over either source alone, and whether performance depends on assigning its weighted connections to the original emotion labels.

### Procedure

- Trained A0, A1, C1 and C2 for seeds 42, 7, 99, 123 and 1234 (20 completed runs). Reused the five verified E2 runs as the shared hybrid reference (A2 / C0).
- Kept the BCE objective, asymmetric structural loss, tail-aware rarity weighting and structural coefficient (`beta = 0.01`) fixed. Used the saved best validation Tail Macro-F1 at the validation-selected global threshold for each run.
- For C1, applied one fixed permutation (graph seed 42) to both axes of the hybrid adjacency matrix. This reassigns emotion labels to graph nodes while preserving the weighted directed graph up to relabeling. All five training seeds used the same control graph.
- For C2, retained the hybrid edge locations and set each active edge weight to one.
- Computed each difference as variant minus E2 for the same training seed, then averaged the five differences. The run summaries are recorded in `summaries/structure_ablation_repeated_manifest.json`.

### Validation results

| Configuration | Mean Tail Macro-F1 | Sample SD | Mean paired difference vs E2 | Seeds above E2 |
|---|---:|---:|---:|---:|
| E2 – hybrid reference (A2 / C0) | 0.3721 | 0.0284 | — | — |
| A0 – empirical only | 0.3751 | 0.0247 | +0.0031 | 4/5 |
| A1 – semantic only | 0.3715 | 0.0244 | −0.0005 | 3/5 |
| C1 – permuted hybrid | 0.3755 | 0.0233 | +0.0034 | 4/5 |
| C2 – uniform weights on hybrid edges | 0.3731 | 0.0242 | +0.0011 | 2/5 |

### Observations and limitations

C1 scored above E2 in four of five matched runs, with a mean advantage of 0.0034. The original assignment of emotion labels to graph nodes showed no consistent advantage over this fixed permutation. The empirical-only graph also scored above the hybrid in four seeds. All four mean differences from E2 were smaller than 0.0035 in absolute Tail Macro-F1.

This is a descriptive validation comparison under the fixed BCE protocol. The five training seeds measure variability for one permutation. Other permutations, formal equivalence, and test-set performance for these 20 runs were outside this analysis.


---

## Documentation reconciliation – 2026-12-06

This entry preserves all historical experiment records. The thesis topic submitted on 19 October 2026 is **Structured Label Learning for Rare Emotion Detection in Multi-Label Text Classification**. The April proposal and early constraint-aware experiments describe an earlier research direction.

- Experiment 62 records an earlier E2 beta sweep; the final locked E5 development sweep used seed 2026 and validation Tail Macro-F1. Both selected beta = 0.01.
- Earlier exploratory experiments (including 61–64) reported official test results. The final locked selection procedure uses validation data, but the official test set was not historically untouched. Potential influence of earlier test observations on later design decisions cannot be excluded.
- The bootstrap comparisons in Experiment 66 were specified in Methodology v3; formal external preregistration is not established by the repository. The intervals are conditional on the five trained seeds and on resampled support for every tail label.
- Experiment 68 is a completed repeated validation comparison, not a repeated test evaluation. E4−E3 was not a pre-specified bootstrap comparison. No numerical non-inferiority margin was specified for overall performance.
- Remaining work includes classifier-weight geometry, related-label confusion, iterative-stratified split robustness, and literature verification. See `docs/research_scope_and_limitations.md` for interpretation boundaries.

No experiment artifacts, historical metrics or locks are modified by this clarification.


---

## Experiment 69 – Classifier-weight geometry and representation-collapse diagnostics

**Date:** 2026-12-06

### Goal and procedure

Complete the post-training geometry diagnostic planned in Methodology v3 §1.27. Inspect the 27 non-neutral classifier rows of all 30 final checkpoints and 20 repeated ablation checkpoints, with five matched initialization heads as a pre-training reference. No new training or inference was performed. The Colab cells verified checkpoint and initialization-head hashes against their saved metadata. The uploaded diagnostic reports were independently checked against each other and the available original manifest/graph locks. All five initialization cosine matrices and 400 saved trained-minus-initialization metric differences were recomputed successfully (row norms are taken from the saved reports, not recoverable from normalized cosine matrices).

Artifacts: `summaries/classifier_weight_geometry_v1.json` (SHA-256 `cbf99b2602ce4bc60cfdbed8650f96f86a77a22ffb9ae8711a7f643ac8b77881`); `summaries/initialization_geometry_v1.json` (SHA-256 `25dda891daaef48a9e1c6ad95c40fd7dd85bd37b02201fe801afe850e0dc2353`). Raw checkpoint bytes were not independently downloaded for this external report audit.

### Results

Means over five seeds. Effective rank is exp(entropy of normalized singular values) of the row-normalized classifier matrix; its maximum is 27. Alignment is the mean of row-wise graph-weighted cosine averages against the original hybrid graph.

| Configuration | Mean pairwise cosine | Effective rank | Hybrid alignment | Tail alignment | Non-tail alignment |
|---|---:|---:|---:|---:|---:|
| Initialization | 0.00137 | 26.88759 | -0.00215 | -0.00237 | -0.00206 |
| E0 | 0.07481 | 26.60443 | 0.09835 | 0.12018 | 0.08916 |
| E1 | 0.31162 | 24.24717 | 0.45225 | 0.45094 | 0.45280 |
| E2 | 0.28346 | 24.51059 | 0.40747 | 0.45191 | 0.38875 |
| E3 | 0.03020 | 26.84188 | 0.03296 | 0.04467 | 0.02803 |
| E4 | 0.30776 | 23.94331 | 0.48546 | 0.47779 | 0.48869 |
| E5 | 0.27183 | 24.21736 | 0.42924 | 0.48682 | 0.40500 |
| A0 | 0.30769 | 24.60457 | 0.38293 | 0.41426 | 0.36974 |
| A1 | 0.29732 | 24.53299 | 0.38527 | 0.44673 | 0.35939 |
| C1 | 0.28630 | 24.58427 | 0.29198 | 0.34746 | 0.26861 |
| C2 | 0.28431 | 24.52437 | 0.40603 | 0.45042 | 0.38735 |

Initialization sample SD: mean cosine 0.003066, effective rank 0.008511, hybrid alignment 0.006373. E2 and E5 increase mean cosine and reduce effective rank relative to their matched baselines in all five seeds. The largest observed pairwise cosine across all 50 trained checkpoints is 0.68849; the lowest effective rank is 23.68090. No pair exceeds 0.9. These diagnostics indicate broad alignment and reduced geometric diversity, not severe classifier-row collapse. They do not measure encoder representation collapse.

Rarity weighting (E2−E1 and E5−E4) reduces non-tail alignment by 0.06405 and 0.08369 respectively (five of five seeds each), while mean tail alignment changes by +0.00098 and +0.00902 (four of five seeds each). Effective rank increases by 0.26341 and 0.27405 on average. C1 aligns less with the original graph than E2 (0.29198 vs 0.40747), despite similar overall cosine and effective rank. The fixed graph assignment shapes classifier geometry, but Experiment 68 did not establish a predictive advantage for the original graph.

### Interpretation and limitations

Structural alignment is not sufficient for predictive improvement. The full E5 configuration remains below E3 on mean test Tail Macro-F1. The observed geometry does not establish a causal mechanism for predictive errors; classifier biases, encoder features and decision thresholds also matter. Checkpoints were selected by validation Tail Macro-F1 and may come from different epochs, so comparisons describe selected models rather than a fixed-epoch trajectory. Cosine is symmetric even though the structural graph is directed; the original directed non-edge statistic includes reverse-only edges. The diagnostics are descriptive, not independent pairwise significance tests. Related-label confusion and split robustness remain pending.



---

## Experiment 70 – Related-label confusion and error analysis

**Date:** 2026-12-06

### Procedure and verification

Post-hoc descriptive diagnostic using the 30 existing CPU test probability caches (E0–E5, five matched training seeds), fixed validation-selected global thresholds and pinned official test examples. No new training, model inference or threshold selection. All 702 ordered non-neutral label pairs were considered. For a true target i and an absent alternative j, substitution is P(pred_i=0,pred_j=1 | y_i=1,y_j=0); related false positives are P(pred_j=1 | y_i=1,y_j=0), and target recall is conditional on the same exclusive subset. Joint recall uses examples positive for both. Other labels may be present. Undefined rates remain null; in particular, precision is undefined when no positives are predicted, and joint recall is undefined when no joint positives exist.

Artifact: `summaries/related_label_confusion_v1.json`, SHA-256 `2664cd1af542de19a6edc32667e37b0682104026949fb5ba99d166d7cc94c8cb`. External audit verified source-file hashes, all 30 cache hash references against the bootstrap report, 21,060 unique pair records and outcome partitions, rates derived from counts, 840 label F1 records, 30 Tail Macro-F1 values derived from label F1, 147,420 matched metric differences (including nulls) and all 48 geometry/error correlation records. Raw cache bytes were not independently downloaded.

### Selected pairs

Mean substitution rates over five seeds, with exclusive test support (not multiplied by seeds):

| Target → alternative | Support | E0 | E1 | E2 | E3 | E4 | E5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| grief → sadness | 2 | .30 | .40 | .40 | .10 | .10 | .20 |
| sadness → grief | 152 | 0 | 0 | 0 | 0 | 0 | 0 |
| nervousness → fear | 20 | .25 | .22 | .29 | .11 | .10 | .10 |
| fear → nervousness | 75 | 0 | 0 | 0 | 0 | 0 | 0 |
| remorse → embarrassment | 56 | 0 | 0 | 0 | 0 | 0 | 0 |
| embarrassment → remorse | 37 | .05405 | .05405 | .05405 | .05405 | .05405 | .05405 |

Grief has six positive test examples, four jointly labeled sadness. The two exclusive grief examples have sadness scores above grief in every evaluated run, even without structural regularization; none is detected as grief. A ten-percentage-point difference in the seed-averaged substitution rate amounts to one extra event across ten model-example evaluations, not ten independent examples. For nervousness → fear, alternative outranking falls from .85/.84/.84 for E0/E1/E2 to .29/.29/.33 for E3/E4/E5. This descriptive comparison favors the DB classification objective for this pair; it does not establish a general causal explanation.

### Graph categories and geometry associations

Tail-target macro-averages over ordered pairs, then over seeds (not pooled example-level rates), using the original hybrid graph:

| Config | Substitution neither | One-way | Reciprocal | Related FP neither | One-way | Reciprocal |
|---|---:|---:|---:|---:|---:|---:|
| E0 | .02847 | .06828 | .10209 | .03557 | .09350 | .32358 |
| E1 | .03469 | .08179 | .11119 | .04556 | .12580 | .38403 |
| E2 | .02840 | .07439 | .12315 | .03486 | .10236 | .34824 |
| E3 | .01353 | .03019 | .05444 | .01685 | .04803 | .18115 |
| E4 | .01589 | .02852 | .05172 | .02210 | .05640 | .19760 |
| E5 | .01818 | .03453 | .06803 | .02781 | .07488 | .23257 |

Reciprocal pairs already have higher error rates in the unstructured baselines; graph category is not a randomized treatment. E2−E0 reciprocal tail substitution increases by .02106 (5/5 seeds), related FP by .02466 (4/5); E5−E3 increases by .01359 and .05142 (3/5 each). Rarity weighting does not uniformly mitigate predictive errors: E2−E1 reduces reciprocal related FP by .03580 but increases substitution by .01196; E5−E4 increases both (.03497 and .01631).

Exploratory support sensitivity, retaining only pairs with at least 20 exclusive positives: reciprocal substitution means E0/E2=.06911/.07701 and E3/E5=.04685/.04604; reciprocal related FP means E0/E2=.32751/.33961 and E3/E5=.19468/.23800. The substitution pattern weakens, whereas the related FP increases remain. This is a post-hoc restriction changing the target/pair composition, not a pre-specified robustness test.

Pearson / Spearman correlations of seed-averaged cosine changes with seed-averaged prediction changes over 208 ordered tail-target pairs:

| Comparison | Alternative score | Related FP | Substitution | Alternative outranking |
|---|---|---|---|---|
| E2−E0 | .65190 / .69682 | .31133 / .25502 | .22209 / .11960 | .22537 / .25317 |
| E5−E3 | .37643 / .38054 | .33039 / .23401 | .10997 / −.00850 | .05026 / .06892 |

### Interpretation and limitations

Greater geometric alignment is associated more strongly with increases in absent-alternative scores than with actual label substitution. Evidence for systematic substitution is weak and support-sensitive, especially under DB Loss. This complements Experiment 69: structural alignment occurs without severe classifier-row collapse or established predictive improvement. Related false-positive increases are a plausible contributor to the observed trade-offs, not a demonstrated causal mediation of Tail Macro-F1. Scores are not necessarily calibrated; threshold and recall changes also affect error rates. Ordered pairs share examples and labels, reverse directions share cosine changes, and five seeds reuse the same test examples. Correlations are descriptive, not independent significance tests. The official test benchmark was previously observed; no configuration is selected from these diagnostics. Split robustness remains pending.


---

## Experiment 71 – Iterative-stratified split robustness (interim progress)

**Date:** 2026-12-06

**Status:** 71A–C complete; 71D training implementation prepared, GPU preflight pending; 0/20 new training runs completed. No alternative-split model inference or test evaluation performed.

### 71A – Protocol specification

The design was recorded before generating alternative splits in [the Experiment 71 protocol](docs/experiment_71_split_robustness_protocol.md) (PR #9). Five split seeds (3407–3411), four principal configurations (E0, E2, E3, E5), fixed training seed 42, original fixed eight tail labels, and unchanged parent hyperparameters, including beta=0.01, alpha=0.5 and top-k=5. The official benchmark remains the primary evaluation.

### 71B – Split generation

The pinned simplified GoEmotions partitions were pooled in original train/validation/test order (54,263 unique IDs). First-order iterative stratification (iterative-stratification 0.1.9) used an 80/20 split followed by a 50/50 split of the held-out portion, with the same seed in both stages. All five planned splits were generated without seed replacement. Index inventories were externally checked for hashes, disjointness, exhaustiveness and pairwise test overlap; all label supports were subsequently checked against the pinned dataset in 71C.

| Split seed | Train | Validation | Test | Exact shared train/test texts |
|---:|---:|---:|---:|---:|
| 3407 | 43433 | 5403 | 5427 | 42 |
| 3408 | 43453 | 5381 | 5429 | 31 |
| 3409 | 43424 | 5411 | 5428 | 37 |
| 3410 | 43467 | 5406 | 5390 | 32 |
| 3411 | 43361 | 5451 | 5451 | 36 |

All 28 labels occur in every partition. Test grief support is 9–10 instead of 6 in the official test; relief support is 18 instead of 11. All five training partitions have identical marginal positive label counts. Alternative test sets share 470–568 examples per pair (Jaccard 0.0454–0.0554). The official train/test partitions already share 32 unique exact texts. These overlaps are reported, not removed; ID disjointness is not text-level independence.

Artifacts under `split_robustness_v1/`:
- `configs/split_generation_protocol_lock.json`: SHA-256 `04067e62470d18fef209758625e1137188fd962d4730c2c27334244d3b5e36a5`
- `configs/pooled_dataset_lock.json`: SHA-256 `35ffcc6a157eb05017ec765e2dd6e75a154a299c9b6a1c562645dc60957e0b48`
- `summaries/split_generation_manifest.json`: SHA-256 `1f81ca70cd4ecd10afcee0c7d8dc57bad179f6093c109e1b5e28e6b8d4ad542a`
- Five immutable split index JSON files.

### 71C – Split-specific training assets

The Colab cell verified all partition dataset hashes and label supports, and exactly reconstructed the original empirical graph and rarity weights before constructing new assets. Each new training partition independently supplies its empirical co-occurrences, conditional probabilities, percentile ranks, hybrid graph, rarity weights and DB Loss positive/negative frequencies. The verified frozen definition-based semantic matrix is reused. The exported five asset bundles were checked for file/array hashes and internal numerical consistency; raw dataset co-occurrences were not separately reconstructed outside Colab.

| Split seed | Active edges | Shared official edges | Edge Jaccard |
|---:|---:|---:|---:|
| 3407 | 135 | 128 | .901408 |
| 3408 | 135 | 131 | .942446 |
| 3409 | 135 | 126 | .875000 |
| 3410 | 135 | 127 | .888112 |
| 3411 | 135 | 126 | .875000 |

Pairwise alternative graph edge Jaccard ranges from .836735 to .901408. Rarity weights are identical across the five new splits because their marginal positive counts are identical; weights range from .409859 to 2.990024. DB Loss negative frequencies and training sample counts vary with split size. These are preparation diagnostics, not predictive robustness results.

Artifacts: `configs/asset_generation_protocol_lock.json` (SHA-256 `6170d360458dedc972fd7c176e6964076aae729d7c2ab2ff8320cd350d6e65fc`), `summaries/training_assets_manifest.json` (SHA-256 `20771497d182a20bfc3472e3aa159f9a186f6e2bb63fe50eec18dd28c4f9f290`), and five split-specific input directories containing structural NPZ, DB frequency pickle and asset lock.

### 71D – Training implementation preparation

A standalone Python training cell (`experiment_71d_training.py`) was prepared for Colab with a preflight-only mode and run-level resumability. Syntax, synthetic structural loss/gradient parity and threshold-selection checks were reported as passing during implementation. Real GPU preflight, actual initialization/model/loss checks in Colab, and all 20 training runs remain pending. GPU availability is the current blocker. Do not start training before reviewing successful preflight output and the generated training protocol lock. The notebook and standalone code are not committed by this documentation update.

### Next steps and interpretation boundaries

Complete GPU preflight, then train all 20 configurations with validation-only selection and freeze the selections before separate test evaluation (71E). Report paired within-split differences and all planned runs. Overlapping partitions, historical dataset exposure, exact-text duplicates, and one fixed training seed limit interpretation; this is a secondary split sensitivity study, not independent external validation. No new predictive performance claim is made at this stage.


---

## Notebook reproducibility maintenance and submission scope

**Date:** 2026-12-09

**Status:** Existing official-split experiments and 71B–C preparation retained; 71D GPU preflight pending; 0/20 alternative-split training runs reported complete.

During a Colab rerun, exact serialized-report comparisons in initialization geometry and related-label confusion blocked reuse of existing diagnostic artifacts. The comparison code was revised to permit small floating-point differences while retaining structural and content checks and preserving existing files. Both revised cells subsequently completed according to the notebook operator. No new predictive result is claimed from these maintenance runs.

The 71B generation cell then stopped at its immutable protocol lock after a runtime dependency change (the current datasets version was 5.0.1). Rather than replacing historical provenance or regenerating the splits, separate saved-artifact verification paths were introduced for 71B and 71C. The operator reported successful completion of both revised cells. These paths reuse previously generated inputs; they do not establish fresh generation reproducibility under the changed environment. Historical generation locks remain the reference for their original environments.

The 71D cell was revised to support verification and reuse of completed runs separately from new training. The revised cell has not yet passed a real GPU preflight. The GPU session expired before this could be performed; the notebook was saved and downloaded by the operator. A clean end-to-end Run all validation is still outstanding. Do not treat successful saved-artifact checks as evidence of new model training or alternative-split evaluation.

### Completion plan

- Retain the official-split 30-run study, paired bootstrap, validation-only structure ablations and post-hoc geometry/error diagnostics as the completed primary research evidence.
- Prepare a separate 71E evaluation implementation that refuses evaluation until all 20 planned 71D runs and validation-selected checkpoints are verified. No test-based selection or tuning.
- Resume 71D with training disabled for initial GPU preflight; review its output and lock before enabling training.
- Prepare the final report, methodology reconciliation and reproducibility instructions in parallel with GPU availability. Target submission December 11, 2026, with December 18 as the final planning deadline.
- If computing resources prevent completion, explicitly report Experiment 71 as incomplete, separate preparation diagnostics from predictive evidence, and confirm any required scope change with the supervisor. Do not invent or extrapolate missing results.

This entry records operator-reported execution status and implementation maintenance, not a new experiment or a fresh independent runtime audit. No notebook or checkpoint files are included in this documentation-only change.


---

## Experiment 71D – GPU preflight and initial training; research manuscript draft

**Date:** 2026-12-10

**Status:** 71A–C complete; 71D GPU preflight passed; 3/20 alternative-split training runs reported saved; 71E test evaluation pending. This supersedes the execution status recorded on December 9 without changing historical entries.

### GPU preflight and protocol

The Colab execution used a Tesla T4 (CUDA 13.0, PyTorch 2.14.1+cu130, Transformers 5.22.1, Python 3.13.18). Runtime dependencies recorded in the operator-provided output: NumPy 2.4.6, datasets 5.0.1, safetensors 0.8.0, tokenizers 0.23.3, SciPy 1.16.3, scikit-learn 1.6.1 and huggingface-hub 1.33.0. Matmul TF32 was disabled and cuDNN TF32 was enabled.

The saved 71B/71C artifact chain and all five train-only asset bundles were verified. The initial GPU preflight passed initialization and forward/backward smoke checks for all 20 split/configuration combinations, without an optimizer step. The subsequent training session reported that the existing protocol matched the runtime and implementation, and reused the successful preflight after rechecking the dataset and assets.

Training lock: `split_robustness_v1/configs/robustness_training_protocol_lock.json`, SHA-256 `e21bf3283ca1c38d6e98280c6296de3781c105c3d4e14bb4b10752d156d7f869`.

### Initial training progress

All runs below use split seed 3407 and training seed 42. Selection uses validation Tail Macro-F1; these are not test results.

| Configuration | Best observed validation Tail Macro-F1 | Epoch | Global threshold | Status |
|---|---:|---:|---:|---|
| E0 | 0.379577 | 3 | 0.15 | Saved |
| E2 | 0.368702 | 3 | 0.15 | Saved |
| E3 | 0.456687 | 2 | 0.45 | Saved |
| E5 | 0.452896 | 2 | 0.45 | Interrupted; provisional only |

The supplied training output confirms saved E2 and E3 runs (2/20 and 3/20 respectively) and verification of the previously saved E0 run. The Colab session disconnected during E5 epoch 3, after the last logged batch 2400/2715; there is no completion or save confirmation for E5. The cause of the disconnection is not established by the log.

The current implementation resumes at completed-run boundaries, not within a batch or epoch. On the next compatible GPU runtime, reverify the saved artifacts and protocol before training, skip verified completed runs and restart the unfinished E5 run if no valid completed artifact exists. Do not overwrite protocol locks or alter the experimental design to accommodate the interruption. GPU availability is the remaining training dependency.

No alternative-split test evaluation has been reported. The validation observations from one split, including the incomplete E5 run, do not establish predictive robustness. Complete and freeze all 20 selections before 71E; retain the planned paired comparisons and descriptive interpretation.

### Manuscript preparation

A detailed English ACL-style preliminary manuscript, *Structured Label Learning for Rare Emotion Detection in Multi-Label Text Classification* (draft v0.9), was prepared in Overleaf. The latest exported PDF contains 50 pages, 11 figures and 31 tables. It documents the completed official-split 30-run study, 20 additional validation-only ablation runs, paired bootstrap analysis, classifier-weight geometry, related-label error diagnostics, the alternative-split preparation and protocol, discussion, conclusions, limitations and ethical considerations.

The operator reported successful compilation after replacing inline TikZ/pgfplots plots with vector PDF figures, removing a duplicate bibliography-style declaration, correcting a duplicate figure and unresolved table reference in the split-robustness section, and adjusting the rare-label support figure layout. The latest draft was inspected for these specific presentation issues. This is a preliminary manuscript, not a fully audited publication-ready paper. No new alternative-split predictive result is claimed in it.

### Next steps

- Send the preliminary manuscript and weekly progress update to the supervisor on December 11, requesting feedback on scope, structure and expected final length.
- Resume 71D on a compatible GPU; perform 71E only after all 20 selections are verified and frozen.
- Prepare a separate condensed manuscript version while preserving the detailed draft; integrate the robustness results if available.
- Complete the reproducibility and supplementary appendices, verify citations and reconcile reported numerical values and protocol details against the saved artifacts.
- Complete the final report by the December 18 planning deadline, explicitly disclosing any unfinished experiments if GPU resources remain limiting.

This documentation entry records operator-reported execution and manuscript status, supported by supplied Colab output and the exported draft. It is not an independent rerun or audit of the Drive checkpoint files. No notebook, training code, protocol lock, checkpoint or manuscript file is modified by this repository update.


---

## Experiment 71D–E – Completed split-robustness evaluation

**Date:** 2026-12-15

**Status:** All 20 alternative-split training runs and all 20 test evaluations complete. This supersedes the interim December 10 status. The primary official-split experiment (30 runs) and the additional validation-only structure ablations (20 runs) remain unchanged. The three planned training series now contain 70 completed runs in total, excluding earlier development experiments.

### Execution and provenance

The interrupted 3407 E5 run was subsequently found to have a valid saved result; its selected validation Tail Macro-F1 was 0.452896, epoch 2, threshold 0.45. Subsequent Colab sessions reused verified completed runs and restarted unfinished runs at run boundaries. The December 14 training output confirmed 20/20 completed runs and the final training manifest. The December 15 CPU evaluation output confirmed 20/20 test runs, using the previously selected checkpoints and thresholds. No test-based selection or additional hyperparameter tuning is reported. All five split seeds (3407–3411) and four configurations (E0, E2, E3, E5) are represented; training seed 42 is fixed.

The exported summary archive contains four JSON files and 20 NPZ probability caches. SHA-256 values of the four JSON files were checked against the previously recorded generation/training/evaluation hashes:

| Artifact (relative to split_robustness_v1/summaries/) | SHA-256 |
|---|---|
| split_generation_manifest.json | `1f81ca70cd4ecd10afcee0c7d8dc57bad179f6093c109e1b5e28e6b8d4ad542a` |
| training_assets_manifest.json | `20771497d182a20bfc3472e3aa159f9a186f6e2bb63fe50eec18dd28c4f9f290` |
| robustness_training_manifest.json | `f9713b87ceddd4936341b807c3a55cbe078e9fd78a27645ea5b0a47792f092ff` |
| robustness_test_metrics_cpu.json | `bef6fa2451d5f684280c46196b7b4819172582b2e49f8d568c45bd7f54613e66` |

Training protocol SHA-256: `e21bf3283ca1c38d6e98280c6296de3781c105c3d4e14bb4b10752d156d7f869`. Evaluation protocol SHA-256 recorded in the evaluation report: `0c81b6f57fd3a98d86d58e93a519d292fa612fc95915d12f3b05a8cb732ae1f0`. The latter is a recorded reference, not a hash independently recomputed from the lock file in this export.

The exported manifests declare completion and no test-based selection; the evaluation manifest references the matching training manifest hash. The archive inspection and saved reports support the results below. The operator's notebook output also reports verification of the upstream asset chain and completed checkpoints. This does not constitute a fresh inference run or independent verification of the checkpoint bytes or reconstruction of individual ground-truth labels; those files are not included in the summary archive. The cache and metric checks reported in the preceding review concern saved-artifact integrity and internal consistency, not a new experiment.

### Test Tail Macro-F1 by split

| Split seed | E0 | E2 | E3 | E5 |
|---:|---:|---:|---:|---:|
| 3407 | 0.36184 | 0.35640 | 0.43176 | 0.43390 |
| 3408 | 0.39987 | 0.37851 | 0.52339 | 0.50175 |
| 3409 | 0.33998 | 0.31139 | 0.48655 | 0.48601 |
| 3410 | 0.34924 | 0.35211 | 0.47255 | 0.49004 |
| 3411 | 0.38192 | 0.37099 | 0.46283 | 0.45005 |

### Aggregate test metrics

Mean ± sample SD across five split seeds, fixed training seed. These are descriptive statistics, not confidence intervals.

| Metric | E0 | E2 | E3 | E5 |
|---|---:|---:|---:|---:|
| Tail Macro-F1 | 0.36657 ± 0.02436 | 0.35388 ± 0.02605 | 0.47541 ± 0.03353 | 0.47235 ± 0.02890 |
| Micro-F1 | 0.56172 ± 0.02102 | 0.55375 ± 0.02251 | 0.60288 ± 0.00450 | 0.60247 ± 0.00473 |
| Macro-F1 | 0.46667 ± 0.01236 | 0.45866 ± 0.01526 | 0.52159 ± 0.00945 | 0.52006 ± 0.00943 |
| Macro-AP | 0.49179 ± 0.00643 | 0.48898 ± 0.00768 | 0.52466 ± 0.00980 | 0.52237 ± 0.00869 |
| Tail Macro-AP | 0.38483 ± 0.01777 | 0.37603 ± 0.01980 | 0.45717 ± 0.03207 | 0.44993 ± 0.02751 |
| Macro-MCC | 0.45853 ± 0.00858 | 0.45280 ± 0.01061 | 0.50561 ± 0.00937 | 0.50416 ± 0.00944 |

### Prespecified matched Tail Macro-F1 comparisons

| Comparison | Mean difference | Sample SD | Positive / negative / ties | Official-split mean difference |
|---|---:|---:|---:|---:|
| E2−E0 | −0.01269 | 0.01251 | 1 / 4 / 0 | −0.0188 |
| E5−E3 | −0.00306 | 0.01496 | 2 / 3 / 0 | −0.0246 |
| E5−E2 | +0.11847 | 0.04119 | 5 / 0 / 0 | +0.1077 |

For E5−E2 all six reported test metrics improve in all five matched splits. E3 has the highest observed mean for all six metrics; E5 does not show a consistent additional benefit over E3. The mean direction of each principal contrast agrees with the official benchmark, while the mean negative E5−E3 difference is smaller in the alternative-split study. This is evidence of directional robustness within the investigated setting, not proof of equivalence or statistically significant superiority across independent partitions. The official benchmark averages across training seeds; the alternative study averages across splits with one training seed, so their variability is not directly interchangeable.

### Interpretation, limitations, and closure

The results support the value of imbalance-aware classification and do not support a consistent incremental predictive benefit from the proposed frequency-aware attractive structural regularizer. Geometry and related-label diagnostics remain descriptive; no causal explanation is established. Alternative partitions overlap, exact-text duplicates are retained and reported, and the pooled dataset has historical development/test exposure. No independent external validation, generalization to other datasets, formal equivalence, or naive independent-split inference is claimed. No further training or test-driven redesign is planned within the current research scope.

The preliminary manuscript was shared with the supervisor on December 11 (operator report). The remaining work is to integrate the final robustness results into the manuscript, reconcile the abstract/discussion/conclusion and limitations, prepare the concise final version and reproducibility appendices, audit references and numerical claims, and provide the requested December 16 midweek Teams update ahead of the December 18 target submission. Preserve the earlier manuscript and immutable experimental artifacts.

This is a documentation-only update. No experimental code, model checkpoint, protocol lock, probability cache, or manuscript is changed by this PR.


---

## Final numerical audit and manuscript reconciliation

**Date:** 2026-12-16

**Status:** All 70 planned training runs remain complete. Research Paper v2.2 contains 30 pages, including supplementary and reproducibility appendices. The December 16 audit reviewed saved experimental artifacts, predictions, ground-truth labels and classifier weights; no new model training was requested.

### Audit scope and evidence

The audit reviewed the principal official-split experiment (30 models), alternative-split test evaluation (20 models), validation-only structural ablations (20 additional models), paired bootstrap, classifier geometry and related-label diagnostics. The audit conversation reports agreement between the saved results and manuscript tables after recomputation, including the principal matched contrasts, per-label metrics and geometry/error associations. Retain the audit scripts and machine-readable comparison results in a subsequent repository update; this documentation entry alone is not executable evidence of every reported comparison.

Two read-only Colab exports completed according to the supplied execution logs. Their downloaded archive SHA-256 values were independently recomputed during this documentation update:

| Export | SHA-256 |
|---|---|
| Ground-truth labels (official test/validation and five alternative test partitions) | `917285bf3cbefab027ac11bd71d3b94761c198ccfd80e38336a07edcccce3fc1` |
| Classifier weights (50 selected trained models and five initial states) | `adb60636505155e7557fdff0e8589fa8e658505dce58e3abc1b0c6fe15793fcd` |

The operator's classifier export log reports 55/55 successful matrix exports, each of shape 28 x 768 and dtype float32, including checkpoint/source checks. This is not a new inference run or independent access to the full checkpoint files.

### Independently repeated threshold-control check

During preparation of this entry, the five E0 validation probability caches, official validation and test ground-truth arrays, five E0 test caches, and the original `final_test_metrics_cpu.json` were opened again. Per-label F1 was evaluated on the validation grid 0.05 through 0.95 in increments of 0.05; ties within absolute tolerance 1e-12 favoured the higher threshold. The selected thresholds were applied to saved test probabilities. All six aggregate metrics for each of the five seeds (30 values) matched the original test report exactly in this rerun.

| Training seed | Test Tail Macro-F1, validation-selected per-label thresholds |
|---:|---:|
| 42 | 0.3979292260 |
| 7 | 0.3536683567 |
| 99 | 0.3661377110 |
| 123 | 0.3994307402 |
| 1234 | 0.3931606950 |

The original E0 global-threshold mean is 0.3485195670725831 and the recomputed per-label-threshold mean is 0.3820653458049160. Their difference is +0.03354577873233294 (four decimal places: +0.0335). Four of five seeds improve. The manuscript's rounded endpoint values 0.3485 and 0.3821 are correct; the proposed change from +0.0336 to +0.0335 avoids subtracting already rounded means. The control demonstrates threshold adjustment, not probabilistic calibration or guaranteed improvement. No test labels were used to select the thresholds in this rerun.

### Interpretation and remaining work

The audit does not change the principal scientific conclusion: imbalance-aware classification provides the strongest consistent predictive benefit, while the proposed frequency-aware attractive structural regularizer does not establish a consistent additional benefit. The earlier cautions about historical test exposure, overlapping splits, fixed robustness training seed, descriptive geometry/error associations and lack of an equivalence margin remain applicable.

The audit conversation also identified potential rank sensitivity when Spearman correlations are computed from rounded serialized differences; use full-precision underlying pair records rather than rounded differences when reproducing these correlations. This observation should be retained with the executable audit implementation.

Remaining submission tasks: preserve and publish the audit code and comparison outputs; reconcile the final manuscript rounding and float placement; prepare a submission notebook with explicit safe execution controls without altering immutable experimental protocols; verify a clean execution path; update the repository with the final manuscript and notebook. Supervisor clarification of AI-use requirements is pending. Do not claim a fresh full training reproduction, independently rerun model inference, or final institutional approval.

This PR changes documentation only. No notebook, manuscript, training code, model checkpoint, protocol lock, probability cache or experimental result is modified.
