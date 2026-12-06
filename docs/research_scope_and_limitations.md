# Research scope and interpretation boundaries

**Status date:** 2026-12-06

## Scope and document history

The thesis topic submitted on 19 October 2026 is **Structured Label Learning for Rare Emotion Detection in Multi-Label Text Classification**. Its purpose is to investigate whether explicit empirical and semantic label relationships and frequency-dependent structural learning improve rare-emotion recognition on full multi-label GoEmotions. Alternative encoders and advanced heads are optional extensions, not completed experiments. The investigation does not require a positive outcome.

The April proposal v0.4 and early interim summary reflect a previous constraint-aware research direction. The October Methodology v3 and subsequent dated protocol clarifications describe the later structured-learning design. The root-level October literature review and the November review in docs are historical versions; use the latter as the current review. Preserve the historical documents rather than rewriting the original plans retrospectively.

Current reporting question (clarification, not a retroactive change to the locked selection metric): Can frequency-aware structural regularization combining empirical and semantic emotion-label relationships improve rare-emotion recognition beyond imbalance-aware training and non-tail-aware structured learning in the full 28-label multi-label GoEmotions setting, and what trade-offs does it introduce in overall classification performance?

## Method and interpretation

- The classifier predicts 28 labels; the graph uses 27 non-neutral labels. Tail Macro-F1 evaluates the eight fixed rare labels. Rarity weighting is continuous across the 27 structural labels.
- Empirical relations use P(j|i), with row i the target and column j the source. Graph adjacency direction (i,j) must not be confused with the direction of structural influence, from source j toward target i.
- Source detachment blocks the structural gradient through the source vector for that edge only. The same vector may be updated as a target elsewhere or by classification loss. The graph does not enforce that sources are more frequent than targets. Thus frequency-aware directed structural regularization is a more precise description than guaranteed head-to-tail transfer.
- Positive off-diagonal percentile ranks are mapped by (rank - 1)/(N - 1) when N > 1, with original zero entries kept at zero. Zero preservation does not in general guarantee that every positive input stays positive.
- Attractive cosine regularization can reduce label separation; sparsification and source detachment do not by themselves establish that collapse is absent. Experiment 69 completed checkpoint geometry diagnostics: broad alignment and reduced effective rank, but no evidence of severe classifier-row collapse. Experiment 70 completed related-label error diagnostics; score associations were stronger than substitution associations, and no causal mediation was established.
- The literature review identifies a candidate methodological contribution, not proof of global novelty. Verify the closest related work before making stronger originality claims.

## Evaluation boundaries

- The locked final protocol selects beta, checkpoints and global thresholds using validation Tail Macro-F1. Earlier exploratory experiments reported official test results, so the benchmark was not historically untouched. Potential influence on later research decisions cannot be excluded. Do not equate absence of test-based selection in the final protocol with absence of prior test exposure.
- Earlier E2 beta development and the final locked E5 beta sweep are separate procedures, despite the identical selected beta.
- The paired bootstrap comparisons were specified in Methodology v3. External formal preregistration is not established by the repository. Intervals describe test-example resampling uncertainty conditional on the evaluated training seeds and positive support for every tail label; across-seed sample SD is separate.
- E5 does not improve mean test Tail Macro-F1 over E3. The E5−E3 interval includes zero; this is not evidence of equivalence. E4 has a small descriptive advantage over E3, but E4−E3 was not a pre-specified bootstrap comparison.
- Experiment 68 evaluates repeated graph ablations on validation, not test. One fixed permutation across five training seeds does not characterize variability across permutations. Neither hybrid superiority nor equivalence is established.
- No numerical overall-performance degradation margin was specified. Report observed trade-offs, not a formal non-inferiority or constraint-satisfaction claim.
- The planned iterative-stratified split robustness study is complementary, not an independent external dataset or a means of erasing prior official-test exposure. Rebuild training-derived statistics for each split; freeze the comparison protocol before examining the new evaluation results.

## Outstanding work

1. Verify the nearest related publications and refine the literature comparison.
2. Classifier-weight geometry and related-label confusion diagnostics were completed in Experiments 69–70; integrate their descriptive findings and limitations.
3. Specify and execute the five iterative-stratified split robustness evaluations without additional test-based tuning.
4. Integrate the results, uncertainties and limitations into the final thesis/report.

This is a documentation clarification. It does not modify any saved runs, thresholds, graph files, or protocol locks.
