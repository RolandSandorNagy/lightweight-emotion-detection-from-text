# Reproducibility — GoEmotions (AI Lab I–II)

Companion to **Research Paper V2.3**, December 2026.

This document describes how to verify the results reported in the paper using the saved experimental artifacts, and how to attempt an independent reproduction from the original upstream inputs. These are distinct procedures: verification of existing results does not demonstrate that a new training run will produce identical weights or scores.

## 1. Entry point and validation status

Use [the current notebook](../notebook/08_goemotions_automatic_reproduction.ipynb) (`08_goemotions_automatic_reproduction.ipynb`) in Google Colab. The notebook is organized in execution order, with environment setup at the beginning, followed by input verification, experimental protocols, training, evaluation and diagnostics. It automatically detects the state of the experiment directory.

| Procedure | Status as of 17 December 2026 |
| --- | --- |
| Complete CPU replay of the published artifacts using the preceding `08_goemotions_final_reproducible.ipynb` revision | Executed successfully in Colab: all 51 code cells completed, with no execution errors and the final replay completion message. |
| Complete CPU replay of the automatic notebook | Executed successfully in Colab on 17 December 2026: 51 consecutive code cells (execution counts 3–53), zero execution errors, all 11 published report/manifest fingerprints verified, and the final replay completion message. |
| Automatic artifact detection, cache/recovery guards and independent-generation paths | Targeted local checks passed; the published-workspace detection and cache-reuse path additionally completed the Colab replay. The fresh-generation/resume path has not been validated by a complete GPU execution. |
| End-to-end independent generation on an empty Drive | Implemented, but not yet validated by a complete fresh GPU execution. |
| Identical model weights or predictions across different runtime configurations | Not established; not required for a scientifically meaningful independent comparison. |

The SHA-256 of the distributed, output-cleared automatic notebook is:

```text
e53e79041c9bb8fbd42f6610484f0609104197d59c425a74ba234ec93f741598
```

Saving a notebook with execution outputs changes this file hash; the artifact hashes in Section 8 are independent of notebook outputs. The executed notebook returned on 17 December 2026 has SHA-256 `31a883d43740dbc1eb75db7133e4f5a2a4507e41e33150d1f0fb3d0094e15390`. Its source matches the distributed notebook except for one removed trailing space in the 71D wrapper; no executable code changed. The execution outputs confirmed 30 official and 20 ablation training records, all 30 official CPU test caches, five alternative-split asset bundles and 20 robustness training/test records, along with the bootstrap and geometry/error diagnostics. No new model training or prediction inference was authorized on the published workspace.

## 2. Quick start

### Verify the paper's original results (recommended for review)

1. Open the notebook in Google Colab, using the account with access to the complete original artifact directory (or a faithful copy of that directory).
2. Select a CPU runtime. No GPU is necessary for the complete saved-artifact replay.
3. Start with a fresh runtime and select **Runtime → Run all**.
4. Authorize Google Drive mounting when prompted. Keep the notebook connected until the final cell completes.
5. Check the final `PASS` lines and `SAVED-ARTIFACT REPLAY COMPLETE` message; compare the hashes and numerical reference values below.

The original paper workspace is identified by its frozen main training manifest. The notebook verifies the published report hashes, reuses saved checkpoints and prediction caches, recomputes or displays compatible diagnostics, and does not authorize new training or prediction inference. Package installation, dataset loading, integrity checks and plotting still require time; this is not just a static viewing operation.

### Attempt independent reproduction from an empty Drive

1. Use a separate, empty experiment directory; never remove existing manifests or change the original artifacts to force regeneration. A different Google account is not necessary if a genuinely separate project directory is configured.
2. Select a GPU runtime, preferably matching the original Tesla T4 environment, and verify adequate Drive storage, network access and Colab compute availability.
3. Use the default `ALLOW_EXPENSIVE_COMPUTATION = True`, keep report generation enabled, and run every cell in order.
4. The notebook creates the independent workspace marker and obtains the pinned upstream inputs. It generates missing training and evaluation artifacts under this workspace.
5. If Colab disconnects, reconnect, mount the same Drive and run the notebook again from the beginning. Do not start simultaneous sessions writing to the same experiment directory.
6. On completion, examine `INDEPENDENT REPRODUCTION COMPLETE — compare results with the paper; numerical identity is not assumed.` Compare results against the historical references, not against an expectation of identical file hashes.

Training all stages involves **73 runs**: three development candidates, 30 official-split runs, 20 validation-only ablations and 20 alternative-split runs. It can span multiple Colab sessions; GPU time and Drive capacity are significant. Completed runs are reused, but an interrupted, uncommitted training run is restarted from its locked seed rather than an arbitrary minibatch. If beta selection differs from the paper's 0.01, the notebook stops rather than silently forcing the historical outcome.

The notebook alone does not contain the original checkpoints, prediction caches or complete paper artifact bundle. Existing-artifact verification requires access to those files; an independent execution is intended to generate its own. A separate reviewer's account without the saved files will not automatically be able to replay the original results.

## 3. Automatic execution and artifact protection

There is no manual replay/full/resume selector. Execution is determined by the experiment directory and its locks.

| Detected state | Behavior |
| --- | --- |
| Published paper manifest and all required artifacts | Verify and reuse the published results; expensive regeneration forbidden. |
| Empty experiment directory | Create an independent-workspace marker if authorized; generate the missing stages. |
| Recognized independent workspace containing completed runs | Preserve verified results; generate missing work if authorized. |
| Unrecognized non-empty workspace, incomplete published manifest, or inconsistent artifacts | Stop and require investigation or restoration. |

Relevant configuration (in the initial project setup):

| Setting | Default | Purpose |
| --- | --- | --- |
| `ALLOW_EXPENSIVE_COMPUTATION` | `True` | Allows missing expensive work only in a recognized independent workspace, never in the published workspace. Set `False` to prohibit it. |
| `RUN_REPORTS` | `True` | Evaluate/report and check completeness. |
| `RUN_MODEL_SMOKE_TESTS` | `False` | Optional model smoke tests; not required for replay. |
| `ROBUSTNESS_MAX_NEW_RUNS` | `20` | Limits newly trained alternative-split runs per execution. |
| `TEST_DEVICE_OVERRIDE` | `"cpu"` | Keeps official test evaluation consistent with the paper's CPU prediction caches. |

A final manifest represents a completed stage, not a disposable cache hint. A missing or mismatching member of a completed stage must be restored or investigated. Do not edit checksums, recreate locks to bypass checks, or mix files from different experiments. A partially published output directory may require manual recovery; not every interruption is automatically repairable.

## 4. Runtime and immutable upstream inputs

The initial setup installs Transformers 5.22.1 and iterative-stratification 0.1.9 if the installed versions differ, and installs other required packages only if missing. It runs before model imports. Start a fresh runtime after a package mismatch requiring a restart.

Both validated CPU replays used the following environment (recorded by the notebook):

| Component | Version |
| --- | --- |
| Python | 3.13.18 |
| PyTorch | 2.14.1+cpu |
| Transformers | 5.22.1 |
| Datasets | 5.0.1 |
| NumPy | 2.4.6 |
| scikit-learn | 1.6.1 |
| Accelerate | 1.16.0 |
| Sentence Transformers | 5.7.0 |
| iterative-stratification | 0.1.9 (notebook pin) |

Training was performed using CUDA on Tesla T4 hardware. The runtime environment and relevant GPU training protocol are recorded in the experiment locks. In addition to the packages above, the notebook needs pandas, SciPy, safetensors, NetworkX, Matplotlib and requests. Only the two explicitly pinned packages are enforced by the initial installer; this is not a complete frozen Python environment. For continuation of partially completed work, match the recorded training environment wherever possible. A mismatching protocol/environment check is a reason to investigate, not to discard the lock. Seeds and deterministic settings reduce variability without guaranteeing bitwise equality across hardware, kernels or library versions.

The notebook uses the following immutable upstream revisions rather than resolving the latest version at each run:

| Resource | Repository / configuration | Revision or commit |
| --- | --- | --- |
| Dataset | `google-research-datasets/go_emotions`, `simplified` | `add492243ff905527e67aeb8b80c082af02207c3` |
| Encoder and tokenizer | `distilbert-base-uncased` | `12040accade4e8a0f71eabdb258fecc2e7e948be` |
| Semantic graph encoder | `sentence-transformers/all-mpnet-base-v2` | `e8c3b32edf5434bc2275fc9bab85f82640a19130` |
| Distribution-Balanced Loss implementation | `wutong16/DistributionBalancedLoss` | `14460d0acda6a3e77a8a6a5999b9746243cb1535` |

The author's loss source is retained under the reference-source directory; the adapter is checked against that implementation. The official dataset audit checks label order, split sizes, label frequencies and content hashes. Model, graph, loss, input-bundle and protocol locks establish provenance. Upstream availability and sufficient network access are still prerequisites for a fresh run; Hugging Face authentication may be used for download rate limits without embedding credentials in the notebook.

## 5. Experimental specification

### Data, structural inputs and shared training

The task is multi-label classification with 28 labels. The structural graph excludes neutral (27 nodes); neutral remains a classifier output. Official split sizes are 43,410 training, 5,426 validation and 5,427 test examples. The eight pre-specified tail labels, in study order, are grief, pride, relief, nervousness, embarrassment, remorse, fear and desire. Their official training positive counts are respectively 77, 111, 153, 164, 303, 545, 596 and 641.

The empirical graph is computed from training labels only. Its orientation is row = target, column = source; an edge from source j to target i uses the conditional co-occurrence relation P(source j present | target i present). Semantic similarities are derived from the notebook's fixed emotion definitions using the pinned encoder. The hybrid graph combines these components with alpha = 0.5 and uses directed top-5 neighbors. The structural objective uses asymmetric, source-detached cosine attraction, with uniform or square-root inverse-frequency rarity weighting depending on the configuration. The orientation and loss semantics are checked before training. Configurations sharing a seed reuse the corresponding initialization.

| Parameter | Value |
| --- | --- |
| Main and ablation training seeds | 42, 7, 99, 123, 1234 |
| Development seed (excluded from final runs) | 2026 |
| Optimizer | AdamW |
| Learning rate | 2e-5 |
| Weight decay | 0.01 |
| Training batch size | 16 |
| Maximum token length | 128 |
| Epochs | 3 |
| Learning-rate schedule | Linear, zero warmup |
| Training precision | FP32 |
| Early stopping, gradient clipping | Neither |
| Drop last training batch | No |

### Development and checkpoint selection

Beta is selected on the development validation run of E5 from {0.01, 0.1, 1.0}; the selected value in the paper is 0.01. Select the epoch maximizing validation Tail Macro-F1 (earlier epoch on a tie); select one global threshold per candidate from 0.05, 0.10, ..., 0.95 (higher threshold on a tie). Select beta by validation Tail Macro-F1 (smaller beta on a tie). The final structured configurations use the same fixed beta.

### Official repeated runs

| ID | Classification loss | Structural graph | Rarity weights |
| --- | --- | --- | --- |
| E0 | BCE | None | — |
| E1 | BCE | Hybrid | Uniform |
| E2 | BCE | Hybrid | Square-root inverse-frequency |
| E3 | Author Distribution-Balanced Loss | None | — |
| E4 | Author Distribution-Balanced Loss | Hybrid | Uniform |
| E5 | Author Distribution-Balanced Loss | Hybrid | Square-root inverse-frequency |

E1 and E4 are an append-only extension of the original E0/E2/E3/E5 protocol; each of the six configurations has five runs. The E0 per-label calibration control uses the same five trained E0 models, with per-label validation F1-maximizing thresholds from the same grid and no additional training. These thresholds are frozen before test evaluation.

### Structural ablations and geometry

A0 (empirical-only directed top-5), A1 (semantic-only directed top-5), C1 (permuted hybrid directed top-5) and C2 (uniform weights on the hybrid edge locations) are validation-only graph controls, each with five seeds. These controls are compared with the matched E2 runs. The diagnostics analyze classifier weight geometry across the 50 official/ablation checkpoints and five initializations; related-label error analysis uses the official test caches. No additional model selection on the test data is involved.

### Alternative split robustness (71B–71E)

The robustness workflow uses multilabel iterative stratification to generate five alternative partitions (split seeds 3407–3411). Each partition uses E0, E2, E3 and E5 with training seed 42. The graph and training assets are rebuilt from the corresponding training partition; selection is made on its validation partition. Final test evaluation uses the frozen selected checkpoints and thresholds. The original source-locked stage implementations are retained for provenance; the independent evaluation path binds the evaluator to the independently generated training manifest.

These alternative partitions overlap and are not five independent external datasets. Matched differences and across-split variability are descriptive robustness evidence, not independent replications or a new held-out benchmark.

## 6. Evaluation and expected results

The primary metric is Tail Macro-F1 (unweighted mean F1 over the eight tail labels). Additional metrics include overall Micro-F1, Macro-F1, average precision, tail average precision, Macro-MCC, and per-label precision, recall and F1. Official test scores are reported as mean ± sample standard deviation over the five training seeds.

The following rounded values provide a sanity check against the original paper artifacts. Independent re-training may produce different values.

| Configuration | Tail Macro-F1 | Micro-F1 | Macro-F1 |
| --- | ---: | ---: | ---: |
| E0 | 0.3485 ± 0.0266 | 0.5474 ± 0.0160 | 0.4542 ± 0.0070 |
| E1 | 0.3281 ± 0.0246 | 0.5227 ± 0.0353 | 0.4354 ± 0.0240 |
| E2 | 0.3297 ± 0.0223 | 0.5451 ± 0.0167 | 0.4480 ± 0.0122 |
| E3 | 0.4619 ± 0.0274 | 0.6015 ± 0.0022 | 0.5181 ± 0.0070 |
| E4 | 0.4694 ± 0.0334 | 0.5879 ± 0.0297 | 0.5136 ± 0.0209 |
| E5 | 0.4374 ± 0.0117 | 0.5714 ± 0.0427 | 0.4960 ± 0.0226 |

E0 validation-selected per-label calibration: test Tail Macro-F1 mean = 0.3821.

The paired test-example bootstrap uses 10,000 valid resamples and seed 20261128. Each resample is shared across the compared configurations and training seeds; samples missing positives for a tail label are rejected. The intervals reflect test-example sampling uncertainty conditional on the trained models, rather than independent training variability.

| Comparison (first minus second) | Mean difference | 95% interval |
| --- | ---: | ---: |
| E2 − E0 | −0.0188 | [−0.0299, −0.0078] |
| E5 − E3 | −0.0246 | [−0.0500, +0.0021] |
| E5 − E2 | +0.1077 | [+0.0687, +0.1417] |

For the locked final protocol, model checkpoint, beta and threshold selection decisions are based on training/validation data, not official test scores. The test set is used for final frozen evaluation and subsequent descriptive/uncertainty analysis. Earlier exploratory experiments reported official test results; the test set was not historically untouched. This limits the strength of claims about a completely unseen benchmark.

## 7. Persistent files and notebook stages

The default Google Drive layout is:

```text
MyDrive/goemotions_ai_lab/
├── huggingface_cache/                     # download cache, not experimental results
└── unified_experiments/
    ├── configs/                           # sources, inputs, protocols, beta selection
    ├── graph_rebuild_candidate/           # graph source/audit and generation artifacts
    ├── inputs/                            # locked structural and control graphs
    ├── reference_source/                  # pinned author loss implementation
    ├── initializations/                   # shared initial checkpoint per seed
    ├── beta_development/seed_2026/        # 3 development candidates
    ├── runs/
    │   ├── final_repeated/                # 30 trained checkpoints and results
    │   └── structure_ablation_repeated/   # 20 validation-only trained checkpoints
    ├── validation/                        # validation artifacts
    ├── summaries/                         # metrics, manifests, diagnostics
    │   ├── per_label_calibration_e0_validation/
    │   └── test_probability_cache_cpu/    # 30 official test probability caches
    ├── figures/
    ├── logs/
    └── split_robustness_v1/                # alternative partitions, training assets,
                                           # protocols, 20 runs and test summaries
```

This is a non-exhaustive layout. In addition to summary JSONs, preserve the individual run files, checkpoints (including `best_model.safetensors`), prediction archives, bootstrap draws, initialization files and all input/protocol locks. The independent-workspace marker is `configs/automatic_reproduction_v1.json`; it should not be added to the published workspace. Keep the artifact directory backed up separately from the notebook source.

The notebook's numbered sections follow the experiment dependency order: setup, pinned data, graph and reference loss, model and initialization, input/protocol locks, graph plots, beta development, repeated training and ablations, validation and calibration, official test and bootstrap, geometry and error analysis, alternative split robustness, and final completeness verification.

## 8. Historical artifact fingerprints

The following SHA-256 fingerprints are the original report/manifest references embedded in the automatic notebook. Paths are relative to `unified_experiments/`. A mismatch in published replay is an error, not a trigger to silently regenerate a replacement. Fresh independent results will have independently generated fingerprints.

| Relative path | SHA-256 |
| --- | --- |
| `summaries/final_training_manifest_30_runs.json` | `60f999a90306e4d3e7eb4b5107ba27c06f0acc1c0bdb321af9a91e5338cf6c4b` |
| `summaries/structure_ablation_repeated_manifest.json` | `6339c9173073c83fc447b9172413c509fa187721c2fde3b9eee9cf0f24e1adc5` |
| `summaries/final_test_metrics_cpu.json` | `387ecd980f8acd251ebacf8020dbdc455e8c6de92e2db3fdfeabf3a468c85575` |
| `summaries/paired_bootstrap_test_cpu.json` | `17542a38284bcefbcbf5a3d11e345e8c9ac7656b01c89fc8227036d211d5368f` |
| `summaries/classifier_weight_geometry_v1.json` | `cbf99b2602ce4bc60cfdbed8650f96f86a77a22ffb9ae8711a7f643ac8b77881` |
| `summaries/initialization_geometry_v1.json` | `25dda891daaef48a9e1c6ad95c40fd7dd85bd37b02201fe801afe850e0dc2353` |
| `summaries/related_label_confusion_v1.json` | `2664cd1af542de19a6edc32667e37b0682104026949fb5ba99d166d7cc94c8cb` |
| `split_robustness_v1/summaries/split_generation_manifest.json` | `1f81ca70cd4ecd10afcee0c7d8dc57bad179f6093c109e1b5e28e6b8d4ad542a` |
| `split_robustness_v1/summaries/training_assets_manifest.json` | `20771497d182a20bfc3472e3aa159f9a186f6e2bb63fe50eec18dd28c4f9f290` |
| `split_robustness_v1/summaries/robustness_training_manifest.json` | `f9713b87ceddd4936341b807c3a55cbe078e9fd78a27645ea5b0a47792f092ff` |
| `split_robustness_v1/summaries/robustness_test_metrics_cpu.json` | `bef6fa2451d5f684280c46196b7b4819172582b2e49f8d568c45bd7f54613e66` |

These are selected top-level fingerprints, not an exhaustive checksum inventory. Nested run and input provenance is additionally checked through the notebook's manifest and lock validation. The saved robustness path verifies the existing 71B/71C artifact chain rather than independently regenerating all split memberships and assets. Full fresh generation and artifact verification should not be conflated.

## 9. Troubleshooting and interpretation

| Symptom | Action |
| --- | --- |
| Package version or already-imported-module mismatch | Restart the runtime, run setup first, and use the recorded compatible environment. |
| Hugging Face download/rate-limit issue | Retry after network recovery; use the Colab secret mechanism for a token if necessary. Do not put credentials in the notebook. |
| GPU required for unfinished training | Reconnect using a GPU runtime, the same independent Drive root and compatible dependencies. |
| Missing original manifest, checkpoint, prediction cache or hash mismatch | Restore the correct original artifact from backup. Do not remove locks or replace published outputs with newly produced ones. |
| Independent workspace partially published a run | Inspect its locks and temporary/incomplete files; restore a consistent state or start in a new empty directory after preserving the existing files. |
| Independent beta selection differs | Retain and report the new development outcome; do not describe the run as a completed reproduction under the original protocol. |
| Independent results differ from paper | Report the differences, environment, seed-level metrics and artifact provenance. Investigate before attributing differences to the proposed method. |
| Final completion message absent | Treat the workflow as incomplete. Inspect the first error or interrupted stage, rather than relying on earlier successful output. |

This workflow supports traceability, saved-result verification and a designed independent reproduction path. The current evidence establishes successful CPU replay of both notebook revisions and targeted automatic-workflow checks, not a completed clean-room reproduction of every model. An independently executable workflow also depends on continued upstream access, compatible runtime libraries and sufficient compute/storage.

