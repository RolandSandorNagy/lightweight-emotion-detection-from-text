# Structured Label Learning for Rare Emotion Detection in Multi-Label Text Classification

This repository contains the research code and documentation for an MSc AI Lab project on multi-label emotion classification with GoEmotions.

## Current research deliverables

| Deliverable | Current version |
|---|---|
| Research paper | [Research Paper V2.3 (PDF)](paper/AI_Lab_I_II%20-%20Research%20Paper%20V2.3.pdf) |
| Colab notebook | [08_goemotions_automatic_reproduction.ipynb](notebook/08_goemotions_automatic_reproduction.ipynb) · [Open in Colab](https://colab.research.google.com/github/RolandSandorNagy/lightweight-emotion-detection-from-text/blob/main/notebook/08_goemotions_automatic_reproduction.ipynb) |
| Reproducibility | [REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) |
| Research history | [Research log](research_log.md) · [Archive](archive/README.md) |

Use the current notebook and manuscript above; earlier versions are preserved separately in the archive and are not the current protocol.

## Research question

Can combining empirical and semantic emotion-label relationships with frequency-dependent structural regularization improve rare-emotion recognition beyond imbalance-aware training, and what trade-offs does it introduce in overall classification performance?

The results are mixed. The Distribution-Balanced Loss (DB Loss) baselines substantially outperform the BCE configurations on test Tail Macro-F1. The full tail-aware hybrid configuration E5 does not improve mean Tail Macro-F1 over the DB Loss baseline E3; E4 has a small descriptive advantage over E3 that has not been established by the pre-specified paired comparisons. These outcomes are reported as observed; they do not support a claim that the proposed hybrid method improves the primary metric.

## Dataset and model

- Dataset: `google-research-datasets/go_emotions`, pinned `simplified` configuration, official splits.
- Classifier label space: all 28 labels in that configuration (27 non-neutral emotions plus `neutral`).
- Structural label space: the 27 non-neutral emotions.
- Model: DistilBERT, pinned model revision.
- Primary rare-label metric: Tail Macro-F1 over the eight predefined tail labels.
- The locked final protocol uses validation for beta, checkpoint and threshold selection. Earlier exploratory experiments reported official test results; the test set was not historically untouched.

## Final experiment matrix

Each configuration has five fixed seeds (42, 7, 99, 123, 1234), for 30 completed training runs.

| ID | Classification objective | Structural component |
|---|---|---|
| E0 | BCEWithLogitsLoss | None |
| E1 | BCEWithLogitsLoss | Hybrid graph, no graph rarity weighting |
| E2 | BCEWithLogitsLoss | Hybrid graph with tail-aware graph rarity weighting |
| E3 | Pinned author Distribution-Balanced Loss | None |
| E4 | Pinned author Distribution-Balanced Loss | Hybrid graph, no graph rarity weighting |
| E5 | Pinned author Distribution-Balanced Loss | Hybrid graph with tail-aware graph rarity weighting |

In E5, DB Loss acts in the classification objective and rarity weights act in the structural regularizer. The final shared structural coefficient is `beta = 0.01`, selected once on the designated E5 development run by validation Tail Macro-F1 and then fixed. Checkpoints and global thresholds are selected by validation Tail Macro-F1. Test data is not used for model, beta, or threshold selection.

## Current status (2026-12-17)

- The unified Colab notebook and hash-checked protocol locks define the experiment pipeline.
- All 30 final training runs completed.
- The 30 checkpoints were evaluated on the official test split on CPU using validation-selected global thresholds. Per-label metrics and an E0 per-label-threshold calibration control are also saved.
- E4 has the highest mean test Tail Macro-F1 (0.4694); E3 has the highest mean Micro-F1 (0.6015) and Macro-F1 (0.5181); E5 has the highest mean Macro-AP (0.5248) and Tail Macro-AP (0.4425).
- The pre-specified paired bootstrap was completed with 10,000 valid resamples. The mean Tail Macro-F1 difference was E2−E0 = −0.0188 (95% CI [−0.0299, −0.0078]), E5−E3 = −0.0246 (95% CI [−0.0500, +0.0021]), and E5−E2 = +0.1077 (95% CI [+0.0687, +0.1417]). These intervals measure test-example resampling uncertainty conditional on the five evaluated seeds; they do not replace the across-seed standard deviations.
- Per-label F1 and Average Precision were summarized across seeds for all 28 labels, with a detailed table for the eight tail labels. E3 and E4 lead the tail-label F1 results overall; E5 is not consistently best. The E0 per-label-threshold control improves some tail labels and worsens others.
- Experiment 68 completed 20 additional training runs (A0, A1, C1, C2 across five matched seeds), reusing E2 as the hybrid reference. Validation Tail Macro-F1 means were 0.3751, 0.3715, 0.3755 and 0.3731 respectively, versus 0.3721 for E2. Neither a consistent hybrid advantage nor equivalence is established; this is a validation comparison with one fixed graph permutation.
- The research log records the run-level results, beta-metric correction, bootstrap analysis, and per-label findings.

- Experiment 69 completed classifier-weight geometry diagnostics on 50 selected checkpoints and five initialization heads. Structural regularization increased alignment and reduced effective rank, without evidence of severe classifier-row collapse. Rarity weighting reduced non-tail alignment; geometric alignment did not establish predictive improvement.

- Experiment 70 completed related-label error diagnostics using the 30 saved CPU test caches. Geometry changes were associated more strongly with absent-alternative scores than with substitution; related false-positive increases were observed, but substitution findings were support-sensitive and do not establish causal mediation.

- Experiment 71 completed all five alternative stratified splits and 20 training/test runs (E0, E2, E3, E5). The alternative partitions overlap; their matched comparisons are descriptive robustness evidence, not independent external replications.
- Research Paper V2.3 was delivered to the supervisor. Historical manuscript versions remain in [the archive](archive/papers/).
- The final automatic notebook completed a full Colab CPU replay on 17 December 2026: 51 consecutive code cells, zero execution errors, all 11 published artifact fingerprints verified, without new model training or prediction inference. A complete independent fresh-Drive GPU reproduction has not yet been executed.

## Further work

An independent end-to-end retraining on an empty Drive and any further manuscript revisions remain future work.

See [the reproducibility guide](docs/REPRODUCIBILITY.md), [the protocol/status addendum](docs/current_protocol_status_addendum.md), [the split robustness protocol](docs/experiment_71_split_robustness_protocol.md), and [the research log](research_log.md) for detailed provenance.

## Research scope and historical documents

The current title and scope follow the thesis topic submitted on 19 October 2026. The [April proposal](archive/proposal/) and [early interim summary](archive/docs/interim_summary.md) reflect an earlier constraint-aware direction, not the current protocol. See [the scope and limitations note](docs/research_scope_and_limitations.md). No numerical non-inferiority margin for overall performance was fixed; report trade-offs descriptively.

## Repository contents

- `notebook/`: only the current, validated automatic notebook.
- `paper/`: current manuscript (V2.3).
- [Reproducibility guide](docs/REPRODUCIBILITY.md): setup, artifact reuse, independent generation, experimental protocol, validation evidence and expected results.
- `docs/`: methodology, literature-search corpus, literature review, and current protocol/status clarification.
- `archive/`: earlier notebooks, manuscript drafts, early documents, exploratory plots, and the original proposal with its revision history.
- `research_log.md`: chronological experiment record, retained at repository root.

## Reproducibility

Open the [final automatic notebook](notebook/08_goemotions_automatic_reproduction.ipynb) in Google Colab and follow the [reproducibility guide](docs/REPRODUCIBILITY.md). On a Drive containing the original paper artifacts, it verifies the saved results automatically without new training. On a genuinely empty experiment directory it is designed to generate missing artifacts with GPU training and persistent run-level checkpoints. It uses pinned upstream revisions, fixed seeds and immutable protocol locks. Saved-artifact replay is validated; complete independent retraining remains unvalidated. The original model checkpoints and probability caches are not included in this repository; replay requires access to the original Drive artifacts. A fresh reproduction can require 73 training runs across multiple Colab sessions.

## License

To be determined.
