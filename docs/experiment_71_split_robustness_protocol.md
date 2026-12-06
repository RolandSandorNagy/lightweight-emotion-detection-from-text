# Experiment 71 – Iterative-stratified split robustness protocol

Status: proposed implementation protocol, recorded before generating alternative splits or training models. Parent: Methodology v3 sections 1.24 and 1.26 and the locked final official-split protocol. This is a secondary sensitivity study, not independent external validation.

## Design

- Pool the pinned simplified GoEmotions train, validation and test partitions in their original order; verify all three original split hashes. Preserve all 28 labels and the original fixed eight tail labels.
- Use first-order multi-label iterative stratification, two stages: 80/20 followed by 50/50 within the held-out portion. Pin the implementation and dependency versions before generating splits. Split seeds: 3407, 3408, 3409, 3410, 3411. Use the same seed for both stages of each split, and store exact resulting memberships and order. No seed shopping or rerolling based on results.
- Verify unique example IDs, disjoint and exhaustive partitions, label supports, actual sizes, and duplicate text crossing partitions (report the latter; do not silently deduplicate or change the dataset). If any required label has zero support, halt and document before training rather than silently selecting replacement splits.
- Compare E0, E2, E3 and E5 on every split: 20 runs total. This is the principal comparison subset, not the full factorial matrix.
- Fix training seed 42 for all runs and use identical initial model states and matched data-order seeds across configurations within each split. Train from fresh initialization, never from an official-split trained checkpoint. One training seed per split is a compute-budget decision; it does not estimate within-split seed variability.

## Isolation and locked settings

- Recompute empirical counts and co-occurrences, empirical rank normalization, hybrid graph and rarity weights solely from the current training partition. Recompute DB Loss class frequencies and training sample count from that same partition. Retain the frozen semantic matrix derived from label definitions and verify its original provenance. Do not reuse the original hybrid graph or training-derived weights.
- Preserve the original encoder/tokenizer revisions, preprocessing, DB Loss implementation/settings, asymmetric structural objective, alpha=0.5, top-k=5, rarity formula, beta=0.01, optimizer, batch sizes, schedule, epoch budget and threshold grid from the parent locks. Adapt only split-dependent quantities (including schedule step count if partition size changes). No additional hyperparameter tuning.
- Select checkpoint and global threshold on each split's validation partition by the original Tail Macro-F1 rule (higher threshold wins ties; earlier epoch wins checkpoint ties). Freeze all 20 selections before evaluating their test partitions. No use of split test performance for model selection, tuning, retries or stopping.
- Use separate artifact namespaces, immutable versioned protocol and split locks, and resumable training with verified checkpoints and manifests. Original official-split artifacts remain read-only. Lock exact implementation, dependencies, split hashes, train-derived assets and run settings before training.

## Evaluation

- Primary metric: Tail Macro-F1 on the original fixed tail labels. Report Micro-F1, Macro-F1, Tail Macro-AP, Macro-AP, Macro-MCC and per-label metrics/supports consistent with the parent implementation.
- Report per-split values, mean and sample SD over five splits, and paired within-split differences E2−E0, E5−E3, E5−E2, with sign counts. Compare descriptive direction and magnitude to the original official benchmark, without pooling test examples across splits.
- The repeated partitions overlap and the dataset has already been used for development and evaluation. Split results are not independent replicates or an untouched holdout. Do not use naive independent-sample confidence intervals or claim that this study removes historical test exposure. No formal equivalence or non-inferiority margin is specified.
- Report every planned split and run, failures and limitations; no selective exclusion. If implementation changes are necessary, record a dated amendment before accessing evaluation results.

## Implementation stages

1. CPU-only split generation, support checks and immutable split inventories.
2. CPU-only split-specific training asset construction and verification against the parent formulas.
3. GPU training, resume-safe, 20 runs, train/validation only.
4. Separate test evaluation after all training selections are frozen.
5. Audit and report.

This document does not authorize changes to prior locks and does not claim that any new split or run has been completed.
