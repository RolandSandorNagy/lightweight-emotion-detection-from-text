# Targeted literature and novelty audit

Date: 2026-12-06. This is a supplementary narrative search, not a systematic review or proof of priority. It complements the existing Literature Review and Literature Search Corpus. No experimental protocol or result is changed.

## Search approach

Targeted web searches combined terms for long-tailed multi-label emotion/text classification, empirical co-occurrence, semantic label graphs, conditional probabilities, classifier-weight regularization, asymmetric/stop-gradient regularization and rare labels. Named searches examined GTHL-Emo, TACO, Chochlakis et al., HTTN, LSFA and emotion interrelation anchors. Publisher/author pages, abstracts and accessible paper sections were inspected. Full-text coverage is uneven; no exhaustive bibliographic database export, citation-chain screening or formal duplicate-screening count is claimed.

## Closest verified precedents

| Work | Relevant mechanism | Distinction from this project |
|---|---|---|
| Alrasheedy et al., GTHL-Emo (2026), [Electronics](https://doi.org/10.3390/electronics15061169) | Adaptive imbalance-aware losses, learned label affinities aligned with batch co-occurrence by KL, inter-instance GraphSAGE | Different objective and graph mechanism; Arabic datasets rather than full GoEmotions |
| Gong et al., TACO (2025), [ACL](https://aclanthology.org/2025.acl-long.247/) | Clustering-guided contrastive learning, label descriptions and instance/label embeddings for confusable and rare emotions | Single-label FEC; no direct score comparison with our 28-label task |
| Chochlakis et al. (2023), [ICASSP preprint](https://arxiv.org/abs/2210.15842) | Local/global pairwise emotion representation constraints, including cosine-based terms | Different representations and pairwise objectives; SemEval 2018 rather than our fixed graph on classifier rows |
| Giannouris et al., AnchorBERT (2025), [NLP](https://doi.org/10.1016/j.nlp.2025.100170) | Representative phrase embeddings and attention for emotion interrelations | Anchor-based representation conditioning rather than classifier-row regularization |
| Xiao et al., HTTN (2021), [AAAI preprint](https://arxiv.org/abs/2101.09704) | Learns a prototype-to-classifier parameter transfer from head labels for tail classes | Learned transfer mapping rather than fixed emotion graph or continuous rarity-weighted cosine penalty |
| LSFA (2023), [AAAI](https://ojs.aaai.org/index.php/AAAI/article/download/26259/26031) | Tail positive feature-label pair augmentation informed by head-label variation | Feature augmentation rather than graph-based classifier regularization |
| Huang et al. (2021), [EMNLP](https://aclanthology.org/2021.emnlp-main.643/) | Distribution-Balanced Loss for long-tailed multi-label text classification | Supports the strong imbalance-aware comparator, not a novelty claim |
| Ramakrishnan and Dhinesh Babu (2025), [IEEE Access](https://doi.org/10.1109/ACCESS.2025.3557091) | BERT and clipped asymmetric loss for imbalanced emotion classification including GoEmotions | Additional relevant comparator; not evaluated in the current locked matrix |

## Additional precedents to incorporate into the next literature review revision

| Work | Overlap | Distinction |
|---|---|---|
| Kong et al. (2025), [Preserving Label Correlation for Multi-label Text Classification by Prototypical Regularizations](https://doi.org/10.1145/3696410.3714797) | Explicit co-occurrence and implicit semantic label relations addressed with regularization | Prototype-based regularization and embedding mixing rather than a fixed hybrid graph on classifier weights |
| [A Label Information Aware Model for Multi-label Text Classification](https://doi.org/10.1007/s11063-024-11692-z) (2024) | Directed co-occurrence graph and semantic similarity combined through label graph attention | Document-conditioned label representations and aggregation, rather than training-only classifier-row cosine regularization |
| Chen et al. (2019), [ML-GCN](https://openaccess.thecvf.com/content_CVPR_2019/html/Chen_Multi-Label_Image_Recognition_With_Graph_Convolutional_Networks_CVPR_2019_paper.html) | Directed conditional-probability label graph and semantic label embeddings used to produce classifiers | Image recognition; graph convolution generates classifiers instead of regularizing existing classifier rows |
| [Multi-Label Structure Learning with Ising Model Selection](https://ijcai.org/proceedings/2015/496) (2015) | Graph-based similarity regularization of task parameters, including signed relations | Different graph estimation and Laplacian formulation; demonstrates that classifier-parameter graph regularization predates this work |
| [Routed Expert-Based Emotion Detector for Multi-Label Emotion Classification](https://doi.org/10.1109/OJCS.2026.3688524) (2026) | PPMI graph, directional dependencies, focal/BCE loss, Laplacian regularization and per-label thresholds | Routed experts on English and Chinese benchmarks; not the fixed source-detached hybrid classifier-row objective |
| [Correlation-guided mixture of experts prompt learning for long-tailed multi-label text classification](https://www.sciencedirect.com/science/article/abs/pii/S0950705126006180) (2026) | Correlation-guided routing for imbalanced multi-label text classification | Expert routing and prompt learning, rather than direct graph regularization of a shared classifier |

## Candidate contribution and claims

The individual ingredients are not new in isolation: co-occurrence graphs, semantic label representations, classifier-weight similarity regularization, imbalance-aware losses and head-to-tail transfer all have prior art. The candidate methodological contribution is the particular combination of a fixed sparse directed graph constructed from separately rank-normalized empirical conditional probabilities and frozen emotion-definition similarities, continuous inverse-square-root-frequency weighting of target labels, and source-detached attractive cosine regularization directly on the existing classifier rows. It is evaluated with both BCE and Distribution-Balanced Loss on the full simplified GoEmotions taxonomy. This formulation adds no trainable graph module at inference. The reviewed sources have not established an identical combination; this is a bounded observation, not a claim of being first globally.

The empirical contribution is a controlled evaluation of whether that particular structural prior adds value beyond imbalance-aware learning, including matched seeds, calibration control, source ablations and permuted/uniform structural controls. The completed results do not demonstrate improvement of the full E5 method on the primary metric over E3. The repeated graph ablations are validation-only and do not establish equivalence or generalized graph-permutation effects.

## Implications for discussion and diagnostics

Chochlakis et al. section 4.3 reports limited effects of global regularization and weighting, and degradation for certain local cosine-based constraints. This is a relevant precedent for mixed outcomes, not evidence that the same causal mechanism is present here. TACO explicitly addresses discriminability among similar emotions. These motivate the already-planned classifier-weight geometry and related-label confusion diagnostics. The latter should assess both true co-occurrence and incorrect substitutions; cosine alignment alone cannot establish predictive confusion or representation collapse.

No new baseline training is required by this audit. Clipped asymmetric loss and alternative graph objectives could be separate exploratory extensions if resources allow; they must not silently change the completed protocol.

## Remaining verification

Inspect full methods of newly identified works, check broader citation chains and recent publications, verify bibliography metadata, and incorporate the new sources and narrowed claims in the next editable literature review revision. The existing submitted PDFs are preserved. Numerical comparisons across different datasets, label spaces and evaluation protocols are not valid direct leaderboard comparisons.
