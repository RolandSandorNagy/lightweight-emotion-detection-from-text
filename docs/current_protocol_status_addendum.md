# Current protocol and status clarification

**Updated:** 2026-12-06  
**Scope:** Documentation clarification for the frozen experiment protocol and completed Experiments 65–68. This note does not alter training artifacts, checkpoints, thresholds, metrics, or protocol locks.

## Dataset and label space

The notebook loads `google-research-datasets/go_emotions` at the pinned revision using the `simplified` configuration and the official train, validation, and test splits. The classifier predicts all 28 labels in that configuration: 27 non-neutral emotions plus `neutral`. The structural graph and structural loss cover only the 27 non-neutral emotions. The fixed tail subset contains eight non-neutral labels.

In this project, “full 28-label” means the complete 28-label classifier setup from the simplified GoEmotions configuration. It does not mean combining the separate raw and simplified taxonomies.

## Final six-configuration matrix

| ID | Classification objective | Structure | Tail-aware rarity weighting |
|---|---|---|---|
| E0 | BCEWithLogitsLoss | None | None |
| E1 | BCEWithLogitsLoss | Hybrid graph | No |
| E2 | BCEWithLogitsLoss | Hybrid graph | Yes, in the structural term |
| E3 | Pinned author Distribution-Balanced Loss | None | None beyond the loss implementation |
| E4 | Pinned author Distribution-Balanced Loss | Hybrid graph | No additional graph rarity weighting |
| E5 | Pinned author Distribution-Balanced Loss | Hybrid graph | Yes, in the structural term |

The six configurations were each trained with the five fixed seeds (42, 7, 99, 123, 1234), for 30 final runs. E1 and E4 are the intermediate factorial conditions that extend the original four-run-family protocol. In E5, Distribution-Balanced Loss and graph rarity weighting operate in different parts of the objective: the former is the classification loss; the latter weights the structural regularizer.

## Beta selection and model selection

The locked beta-development sweep used E5 with development seed 2026 and candidates `{0.01, 0.1, 1.0}`. The selected value is `beta = 0.01`, chosen by **validation Tail Macro-F1**; exact ties favor the smaller beta. The selected beta is fixed across structured final configurations. Final checkpoints and global thresholds were also selected using validation Tail Macro-F1, with no test-set selection. The test set was not used to select beta, checkpoints, or thresholds.

The sentence in an earlier section of the research log saying beta would be selected by validation Macro-F1 only conflicts with the final locked procedure. For the completed experiment, the notebook and beta-selection lock are authoritative: validation Tail Macro-F1 was the selection metric. The dated correction is recorded in the research log. Experiment 62 describes an earlier E2 sweep, not the final E5 sweep with development seed 2026. Both selected beta = 0.01; they must not be conflated.

Earlier experiments (including 61–64) reported official test results before Experiment 65. Validation-only selection in the locked final procedure does not establish that the official test set remained historically untouched. Potential influence of earlier test observations on research decisions cannot be excluded.

## Completed evaluation and work remaining

Experiment 65 completed the six-by-five-seed training matrix and evaluated the 30 saved checkpoints on the official test split. Test inference ran on CPU, using the saved validation-selected global thresholds. The cell also evaluated the E0 per-label-threshold calibration control using thresholds selected on validation. The saved test summary includes per-label metrics. The reported test aggregates are descriptive means and sample standard deviations across seeds.

The original test-evaluation cell did **not** compute paired bootstrap confidence intervals. A separate analysis cell subsequently completed the pre-specified 10,000-resample paired bootstrap over complete test examples, using identical resampled indices for paired models and averaging per-seed differences across the five fixed seeds:

| Comparison (first minus second) | Mean Tail Macro-F1 difference | 95% percentile CI |
|---|---:|---:|
| E2 − E0 | −0.0188 | [−0.0299, −0.0078] |
| E5 − E3 | −0.0246 | [−0.0500, +0.0021] |
| E5 − E2 | +0.1077 | [+0.0687, +0.1417] |

The E2−E0 and E5−E2 intervals exclude zero; the E5−E3 interval includes zero. Samples without positive examples for any required tail label were rejected and redrawn. These intervals quantify test-example resampling uncertainty conditional on that support criterion and the five trained seeds. They do not capture between-seed training variation, which is summarized separately by the reported standard deviations. No model, beta, or threshold was selected using these test results.

A per-label analysis was subsequently completed from the saved CPU test summary. Per-label F1 and Average Precision were summarized over the five seeds for all 28 labels; the eight tail labels were also tabulated individually. The predefined tail-label results show:

- E3 and E4 share the strongest Tail-label F1 results overall; E5 does not lead consistently across the eight labels.
- E0 per-label thresholds selected on validation improve relief, pride, and fear F1, slightly improve remorse, leave grief unchanged at zero, and reduce F1 for nervousness, embarrassment, and desire.
- The per-label results are descriptive means and sample standard deviations across five seeds. They do not have separate per-label bootstrap intervals.

Experiment 68 completed the repeated-seed structure-source/control comparison on validation data: 20 additional runs and five reused E2 references. Mean validation Tail Macro-F1 was 0.3721 (E2), 0.3751 (A0), 0.3715 (A1), 0.3755 (C1), and 0.3731 (C2). C1 and A0 each exceeded E2 in four of five matched seeds. This does not establish a hybrid advantage, formal equivalence, or test-set performance for the new runs. C1 uses one fixed graph permutation.

Experiment 69 completed classifier-weight geometry diagnostics on 50 saved checkpoints and five initialization heads. See the research log for the descriptive results and limitations. No severe classifier-row collapse was observed; Experiment 70 subsequently evaluated related-label errors: alignment changes were more strongly associated with alternative scores than substitution. Small supports, threshold effects and dependent pairs limit interpretation.

Remaining analyses:

1. Repeated iterative-stratified split robustness evaluation.
2. Literature verification and final integrated paper/TDK report.

The current test results do not show E5 as the best configuration on Tail Macro-F1: E4 has the highest mean test Tail Macro-F1, while E3 leads on Micro-F1 and Macro-F1 and E5 leads on Macro-AP and Tail Macro-AP. This is a valid mixed/negative outcome for the proposed combination and must not be reframed as an E5 performance improvement.

E4's small mean Tail Macro-F1 advantage over E3 is descriptive; E4−E3 was not among the pre-specified bootstrap comparisons. No numerical overall-performance degradation margin was fixed. See [research scope and limitations](research_scope_and_limitations.md).

## Source-of-truth order

For the completed repeated experiment, use the notebook and its hash-checked Drive locks/manifests for implementation and run identity; use Experiments 65–68 in `research_log.md` for the documented results; use `Methodology.pdf` for the pre-specified rationale and analysis plan, with this dated note clarifying the current status and the beta-metric correction.
