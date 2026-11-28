# AI Lab I–II: Rare Emotion Detection with Structured Label Learning

This repository contains the research code and documentation for an MSc AI Lab project on multi-label emotion classification with GoEmotions.

## Research question

Can combining empirical and semantic emotion-label relationships with frequency-dependent structural regularization improve rare-emotion recognition beyond imbalance-aware training, while preserving overall classification performance?

The results are mixed. The Distribution-Balanced Loss (DB Loss) baselines substantially outperform the BCE configurations on test Tail Macro-F1. The hybrid structural configurations do not improve Tail Macro-F1 over the DB Loss baseline in the five-seed test results. These outcomes are reported as observed; they do not support a claim that the proposed hybrid method improves the primary metric.

## Dataset and model

- Dataset: `google-research-datasets/go_emotions`, pinned `simplified` configuration, official splits.
- Classifier label space: all 28 labels in that configuration (27 non-neutral emotions plus `neutral`).
- Structural label space: the 27 non-neutral emotions.
- Model: DistilBERT, pinned model revision.
- Primary rare-label metric: Tail Macro-F1 over the eight predefined tail labels.
- Development uses validation data only; the test set is reserved for final evaluation.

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

## Current status (2026-11-28)

- The unified Colab notebook and hash-checked protocol locks define the experiment pipeline.
- All 30 final training runs completed.
- The 30 checkpoints were evaluated on the official test split on CPU using validation-selected global thresholds. Per-label metrics and an E0 per-label-threshold calibration control are also saved.
- E4 has the highest mean test Tail Macro-F1 (0.4694); E3 has the highest mean Micro-F1 (0.6015) and Macro-F1 (0.5181); E5 has the highest mean Macro-AP (0.5248) and Tail Macro-AP (0.4425).
- The pre-registered paired bootstrap was completed with 10,000 valid resamples. The mean Tail Macro-F1 difference was E2−E0 = −0.0188 (95% CI [−0.0299, −0.0078]), E5−E3 = −0.0246 (95% CI [−0.0500, +0.0021]), and E5−E2 = +0.1077 (95% CI [+0.0687, +0.1417]). These intervals measure test-example resampling uncertainty conditional on the five evaluated seeds; they do not replace the across-seed standard deviations.
- Per-label F1 and Average Precision were summarized across seeds for all 28 labels, with a detailed table for the eight tail labels. E3 and E4 lead the tail-label F1 results overall; E5 is not consistently best. The E0 per-label-threshold control improves some tail labels and worsens others.
- The research log records the run-level results, beta-metric correction, bootstrap analysis, and per-label findings.

## Remaining analyses

1. Repeat the structure-source ablations and structural controls across seeds; current results are exploratory single-seed results.
2. Run the planned iterative-stratified split robustness analysis.
3. Integrate results, limitations, and pending analyses into the final paper/TDK report.

See [the current protocol/status addendum](docs/current_protocol_status_addendum.md), [the research log](research_log.md), and the methodology document in `docs/` for details. The addendum clarifies the relationship between the frozen methodology, notebook implementation, and current results without changing the locked experiments.

## Repository contents

- `notebooks/`: unified reproducible experiment notebook and exploratory notebooks
- `docs/`: methodology, literature-search corpus, literature review, ideas, and current protocol/status clarification
- `research_log.md`: chronological experiment record

## Reproducibility

The unified notebook pins the dataset and model revisions, verifies inputs and saved run artifacts with hashes, uses fixed seeds and immutable protocol locks, resumes completed runs, and separates CPU/GPU test-probability caches. The notebook is designed to be run in Google Colab with Drive mounted.

## License

To be determined.
