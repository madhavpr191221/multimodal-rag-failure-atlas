# Phase 1 — Image Retrieval Failure Study

> Branch execution plan: [Image Retrieval Baseline Implementation Plan](./image_retrieval_baseline_implementation_plan.md)

## 1. Phase Summary

**Phase identifier:** MMRA-P1  
**Working title:** Perceptual and Compositional Failure Modes in Image Retrieval  
**Status:** Planning  
**Primary modality:** Text-to-image retrieval  
**Secondary modality:** Image-to-text retrieval  
**Research character:** Representation evaluation  
**Phase gate:** Exact-search retrieval baseline and failure study are reproducible and scientifically interpretable

Phase 1 establishes the experimental foundation for the entire project. It studies the representation layer before approximate indexing, generation, user interfaces, or video are introduced. The phase asks whether a frozen vision-language embedding space preserves the distinctions required for reliable retrieval and whether observed failures can be predicted from local embedding geometry.

## 2. Research Objective

Determine how a frozen multimodal dual encoder behaves under:

- ordinary image-caption retrieval;
- controlled perceptual corruption;
- compositional and semantic changes;
- hard-negative and near-duplicate distractors;
- corpus-frequency imbalance and embedding-space hubness.

The central output is not merely a benchmark score. It is an evidence-backed explanation of which query properties, perturbations, and geometric conditions cause retrieval failure.

## 3. Primary Research Question

> How do multimodal dual encoders fail under perceptual corruption and compositional change, and which observable properties of the embedding neighborhood predict those failures?

## 4. Secondary Research Questions

1. Which low-level image perturbations most strongly alter retrieval rank?
2. Are count, attribute, relation, and negation changes distinguished reliably?
3. Does retrieval degrade smoothly with perturbation severity or fail discontinuously?
4. Are clean-query failures and perturbation-induced failures geometrically different?
5. Do high-frequency or visually generic corpus items become retrieval hubs?
6. Is top-1 similarity a useful confidence measure?
7. Does relevant-versus-irrelevant score margin predict Recall@k failure?
8. How stable are nearest-neighbor sets under semantics-preserving perturbations?
9. How much apparent compositional ability survives image-blind or text-only controls?
10. Which failures are model failures, and which are caused by ambiguous or incomplete relevance judgments?

## 5. Preregistered Hypotheses

### H1 — Compositional fragility

Attribute, relation, count, and negation changes will cause larger retrieval errors than mild photometric perturbations at comparable human-perceived severity.

### H2 — Margin predicts failure

Queries with a small similarity margin between the strongest relevant item and strongest irrelevant item will have lower Recall@k and greater perturbation sensitivity.

### H3 — Neighborhood instability precedes rank failure

Semantics-preserving perturbations will reduce top-k neighborhood overlap before they change the top-1 result, making neighborhood stability an earlier warning signal than top-1 accuracy.

### H4 — Hubness concentrates errors

A small subset of corpus images will occur disproportionately often in retrieved neighborhoods, and these hubs will contribute more false positives than expected from corpus frequency alone.

### H5 — Aggregate metrics conceal failure families

Queries involving relations, counts, or fine-grained attributes will perform materially worse than the aggregate retrieval score suggests.

### H6 — Confidence is miscalibrated

Raw cosine similarity will be an unreliable predictor of semantic correctness unless conditioned on score margin or local neighborhood density.

### H7 — Some benchmark success is non-visual

Text-only, image-blind, or simple lexical controls will solve a non-trivial subset of compositional examples, so benchmark results must be reported alongside these controls.

## 6. Scope

### In scope

- frozen pretrained image and text encoders;
- exact cosine-similarity retrieval;
- one conventional image-caption retrieval benchmark;
- one compositional stress-test benchmark;
- deterministic image and text perturbations;
- per-query rankings and score preservation;
- retrieval metrics, uncertainty estimates, and subgroup analysis;
- embedding geometry diagnostics;
- manual review of a stratified failure sample;
- a technical Phase 1 report.

### Out of scope

- encoder training or fine-tuning;
- approximate nearest-neighbor indexing;
- rerankers or cross-encoders;
- vector databases;
- retrieval-conditioned generation;
- agent orchestration;
- video retrieval;
- production APIs or deployment;
- an interactive failure browser beyond static inspection artifacts.

### 6.1 Planned library set

The authoritative dependency register is the [library master list](../library_master_list.md).

**Required for Phase 1**

- torch for tensor operations and model inference;
- torchvision for canonical preprocessing and controlled transforms;
- transformers as the initial CLIP or SigLIP model interface;
- pillow for image loading;
- numpy for embedding arrays;
- pandas and pyarrow for manifests and Parquet experiment records;
- scipy for bootstrap and statistical analysis;
- scikit-learn for PCA, calibration, and independent analysis utilities;
- matplotlib for report figures.

**Recommended**

- accelerate for explicit device placement;
- seaborn for statistical visualization;
- tqdm for progress reporting;
- pydantic and pyyaml for validated run specifications.

**Optional only when justified**

- open-clip-torch for an explicit checkpoint-family comparison;
- albumentations, kornia, or scikit-image for perturbations or measurements not covered transparently by Pillow and torchvision.

**Deferred**

- OpenCV;
- FAISS;
- Streamlit;
- LangChain;
- video decoding libraries.

Phase 1 should not install both Transformers and OpenCLIP merely to keep options open. The selected baseline must have one canonical preprocessing and normalization path.

## 7. Experimental Units

The unit of evaluation is a query with:

- stable query identifier;
- query modality;
- source example identifier;
- clean query representation;
- zero or more perturbed variants;
- relevant corpus identifiers;
- optional graded relevance judgments;
- subgroup and perturbation labels;
- complete ranked results with similarity scores.

All aggregate metrics must be recoverable from persisted per-query records.

## 8. Benchmark Strategy

### 8.1 Conventional retrieval benchmark

Use a frozen, documented image-caption evaluation split with multiple captions per image. MS COCO is the leading candidate because it supports conventional text-to-image and image-to-text evaluation and provides enough semantic diversity for subgroup analysis.

Before adoption, record:

- source and download procedure;
- license and redistribution restrictions;
- exact split definition;
- number of images and captions;
- known duplicate or near-duplicate behavior;
- whether relevance means paired-caption identity or broader semantic relevance;
- checksums for the local manifest.

The initial corpus should remain small enough for exhaustive exact search. Scaling is intentionally deferred to Phase 2.

### 8.2 Compositional diagnostic benchmark

Use a benchmark such as SugarCrepe as a separate diagnostic rather than merging its scores with conventional retrieval. It probes whether a model prefers the correct caption over fluent compositional distractors.

Because compositional benchmarks can contain exploitable distribution artifacts, evaluation must include:

- text-only or image-blind controls where possible;
- category-level reporting by replacement, swap, and addition type;
- inspection of linguistic length and frequency cues;
- a statement that benchmark accuracy is not equivalent to general compositional reasoning.

### 8.3 Curated hard subset

Construct a fixed analysis subset from existing licensed examples. Selection criteria should include:

- same nouns but different attributes;
- same objects but different spatial relations;
- different object counts;
- action or role reversal;
- visually similar scenes with different events;
- near-duplicate crops;
- generic backgrounds likely to encourage shortcut retrieval;
- examples where paired-caption relevance is incomplete.

The subset is for diagnosis, not for claiming population-level performance.

## 9. Perturbation Protocol

### 9.1 Image perturbations

| Family | Parameters | Semantic expectation |
|---|---|---|
| Gaussian blur | kernel or sigma severity | Preserve coarse semantics |
| JPEG compression | quality levels | Preserve semantics |
| Brightness | symmetric intensity levels | Preserve semantics within limits |
| Contrast | symmetric contrast levels | Preserve semantics within limits |
| Color shift | saturation or hue levels | Usually preserve semantics |
| Center crop | retained-area levels | Preserve only when subject remains |
| Random crop | deterministic seed and area | May remove evidence |
| Occlusion | area, location, fill policy | Severity-dependent |
| Horizontal flip | binary | Dataset-dependent; may alter text or handedness |

Every transform requires an explicit semantic-validity policy. Cases where evidence is removed must not be described as invariance failures.

### 9.2 Text perturbations

| Family | Example operation | Ground-truth policy |
|---|---|---|
| Paraphrase | wording change with preserved proposition | Preserve relevance |
| Misspelling | deterministic character edits | Preserve relevance |
| Attribute swap | red to blue | Change relevance |
| Count change | two to three | Change relevance |
| Relation swap | left of to right of | Change relevance |
| Role reversal | dog chasing person to person chasing dog | Change relevance |
| Negation | add or remove not | Change relevance |
| Distractor clause | append plausible irrelevant detail | Judgment required |
| Underspecification | remove discriminating phrase | Expand relevance if appropriate |

Perturbations that change meaning require new relevance judgments. Reusing clean labels would invalidate the experiment.

## 10. Experimental Matrix

### Experiment P1-E1 — Clean exact-search baseline

- Run text-to-image and image-to-text retrieval.
- Persist all top-k identifiers and scores.
- Report conventional metrics and confidence intervals.
- Reproduce the run from a frozen manifest.

### Experiment P1-E2 — Perceptual robustness

- Apply each image perturbation at multiple severities.
- Compare paired clean and perturbed query outcomes.
- Measure rank change, neighborhood overlap, and metric delta.
- Identify non-monotonic and catastrophic failures.

### Experiment P1-E3 — Compositional sensitivity

- Evaluate count, attribute, relation, role, and negation diagnostics.
- Include blind or lexical controls.
- Report each category separately.
- Inspect apparent successes that may be caused by benchmark artifacts.

### Experiment P1-E4 — Hard-negative corpus stress

- Insert controlled near-duplicates and semantic distractors.
- Vary distractor count and similarity.
- Measure relevant-item rank displacement and score-margin collapse.

### Experiment P1-E5 — Geometry and predictability

- Compute score margin, neighborhood density, hub occurrence, anisotropy proxies, effective rank, and perturbation overlap.
- Test their association with retrieval correctness.
- Evaluate whether predictors generalize across perturbation families.

### Experiment P1-E6 — Manual failure audit

- Sample failures by family, severity, and confidence.
- Include high-confidence failures and low-confidence successes.
- Distinguish model, annotation, ambiguity, and experimental-pipeline causes.

## 11. Metrics and Statistical Analysis

### Ranking metrics

- Recall@1, Recall@5, and Recall@10;
- mean reciprocal rank;
- median and percentile rank;
- mean average precision when multiple relevant items are defensible;
- nDCG where graded judgments exist.

### Robustness metrics

- paired Recall@k delta;
- relevant-item rank shift;
- top-k Jaccard overlap;
- rank-biased overlap if order sensitivity is required;
- cosine drift between clean and perturbed embeddings;
- perturbation severity at first retrieval failure.

### Geometry metrics

- relevant-to-irrelevant similarity margin;
- top-1 to top-2 margin;
- local neighborhood density;
- corpus-item k-occurrence and hubness skew;
- embedding covariance spectrum and effective rank;
- average pairwise cosine similarity as an anisotropy proxy.

### Statistical requirements

- use paired analysis for clean-versus-perturbed comparisons;
- report bootstrap confidence intervals over queries;
- report effect sizes, not only significance tests;
- avoid treating multiple captions from one image as independent when they share the same visual item;
- disclose all subgroup definitions before interpreting them;
- distinguish exploratory from confirmatory analyses.

## 12. Required Outputs

1. Frozen benchmark manifest and data card.
2. Model card recording encoder identity, revision, preprocessing, and embedding dimension.
3. Clean baseline metric table.
4. Perturbation-by-severity robustness table.
5. Compositional category table with blind controls.
6. Recall and rank confidence intervals.
7. Neighborhood-stability plots.
8. Score-margin and error-reliability plots.
9. Hubness distribution and representative hubs.
10. Embedding-spectrum visualization.
11. Stratified failure gallery.
12. Phase 1 technical report including negative results and limitations.

## 13. Confounders and Validity Threats

| Threat | Consequence | Mitigation |
|---|---|---|
| Incomplete relevance labels | Correct semantic matches counted as errors | Manually audit sampled false positives and use graded labels where feasible |
| Caption leakage or duplicates | Inflated retrieval score | Detect duplicate text and image hashes |
| Perturbation changes semantics | Invalid robustness claim | Define semantic-validity rules and review boundary cases |
| Benchmark language artifacts | Apparent visual reasoning without vision | Add blind and lexical controls |
| Multiple captions per image | Invalid uncertainty estimates | Bootstrap at image level where appropriate |
| Model preprocessing mismatch | Artificial performance loss | Use model-specific canonical preprocessing |
| Cherry-picked failures | Misleading qualitative narrative | Stratified sampling with recorded selection rules |
| Metric multiplicity | Overinterpretation of chance findings | Mark primary metrics and separate exploratory analysis |

## 14. Jira-Style Epic

### Epic

**Epic key:** MMRA-1  
**Epic name:** Establish an exact-search multimodal retrieval baseline and characterize representation failures

### User story

**As a** research engineer evaluating multimodal retrieval,  
**I want** a reproducible exact-search image retrieval study with controlled perceptual and compositional interventions,  
**so that** I can identify representation failures before adding approximate search or generation.

### Research value

This story establishes the semantic retrieval oracle, metric definitions, experiment record format, and first defensible failure claims. All later phases depend on it.

### Dependencies

- approved dataset and license;
- stable benchmark manifest;
- frozen encoder selection;
- sufficient compute for one complete embedding pass;
- agreed primary metrics and perturbation semantics.

## 15. Acceptance Criteria

### AC1 — Frozen evaluation corpus

**Given** the selected benchmark source,  
**when** the evaluation corpus is prepared,  
**then** every image, caption, split, and relevance relationship has a stable identifier and is recorded in a versioned manifest.

### AC2 — Reproducible model specification

**Given** a baseline run,  
**when** its metadata is inspected,  
**then** the encoder identifier, immutable revision, preprocessing policy, embedding dimension, device, precision, and normalization policy are present.

### AC3 — Exact-search baseline

**Given** frozen embeddings and relevance judgments,  
**when** exact cosine retrieval runs twice under the same configuration,  
**then** rankings and aggregate metrics are identical within the declared numerical tolerance.

### AC4 — Metric correctness

**Given** hand-constructed rankings with known answers,  
**when** Recall@k, reciprocal rank, average precision, and nDCG are computed,  
**then** each metric matches the hand calculation and documents its empty-label behavior.

### AC5 — Perturbation provenance

**Given** a perturbed query,  
**when** its record is inspected,  
**then** the parent query, perturbation family, severity, parameters, seed, and semantic-validity status are recoverable.

### AC6 — Paired robustness reporting

**Given** clean and perturbed variants,  
**when** results are summarized,  
**then** paired metric deltas, confidence intervals, rank shifts, and neighborhood overlap are reported by perturbation family and severity.

### AC7 — Compositional controls

**Given** a compositional benchmark result,  
**when** it is presented,  
**then** results are separated by operation type and accompanied by applicable blind or lexical controls.

### AC8 — Geometry analysis

**Given** persisted embeddings and rankings,  
**when** geometry diagnostics run,  
**then** margin, hubness, density, anisotropy proxy, effective rank, and neighborhood stability are reported with explicit definitions.

### AC9 — Failure audit

**Given** the completed experiments,  
**when** qualitative analysis is performed,  
**then** the sample includes stratified successes, ordinary failures, high-confidence failures, and ambiguous-label cases with recorded selection rules.

### AC10 — Claim traceability

**Given** any conclusion in the report,  
**when** its evidence is followed,  
**then** it resolves to a figure or table, experiment configuration, and underlying per-query records.

### AC11 — Negative-result reporting

**Given** a preregistered hypothesis that is unsupported,  
**when** the report is finalized,  
**then** the null or contradictory result is reported without being silently removed.

### AC12 — Scope compliance

**Given** the Phase 1 deliverables,  
**when** scope is reviewed,  
**then** no ANN index, generator, reranker, vector database, video model, or production application is required for completion.

## 16. Work Breakdown

| Story key | Story | Output |
|---|---|---|
| MMRA-101 | Freeze benchmark and relevance policy | Dataset decision record and manifest specification |
| MMRA-102 | Freeze model and preprocessing contract | Model decision record |
| MMRA-103 | Define ranking metrics and statistical protocol | Evaluation specification |
| MMRA-104 | Establish clean exact-search baseline | Baseline run and metric table |
| MMRA-105 | Define and validate image perturbations | Perturbation catalog |
| MMRA-106 | Define and validate text interventions | Semantic intervention catalog |
| MMRA-107 | Run perceptual robustness study | Robustness results |
| MMRA-108 | Run compositional sensitivity study | Diagnostic results and controls |
| MMRA-109 | Run hard-negative stress study | Distractor sensitivity results |
| MMRA-110 | Analyze embedding geometry | Geometry report |
| MMRA-111 | Conduct stratified failure audit | Labeled case-study set |
| MMRA-112 | Write Phase 1 report | Final technical report |

## 17. Definition of Ready

Phase 1 is ready to enter implementation only when:

- primary and secondary tasks are fixed;
- dataset access and licensing are confirmed;
- the evaluation split and relevance policy are written;
- the baseline encoder is selected;
- primary hypotheses and metrics are frozen;
- perturbation semantics are reviewed;
- required outputs and storage estimates are understood;
- no unresolved decision would substantially change the experimental design.

## 18. Definition of Done

Phase 1 is done only when:

- all acceptance criteria pass;
- a clean run can be reproduced from the frozen manifest and configuration;
- all reported aggregates can be regenerated from per-query records;
- confidence intervals and subgroup results are included;
- compositional claims include benchmark-artifact controls;
- at least one model, annotation, ambiguity, and perturbation-induced failure is documented where present;
- supported and unsupported hypotheses are both reported;
- all figures have captions that state the population, metric, and uncertainty;
- limitations and threats to validity are explicit;
- the Phase 1 gate review concludes that exact-search behavior is understood well enough to serve as the oracle for Phase 2.

## 19. Phase Exit Decision

Proceed to Phase 2 only if:

1. exact retrieval is deterministic and reproducible;
2. semantic relevance and index overlap are clearly distinguished;
3. per-query rankings are persisted;
4. difficult-query strata can be identified;
5. failure claims survive manual audit;
6. remaining uncertainty is documented rather than hidden.

## 20. References and Planning Inputs

- [CLIP research overview](https://openai.com/index/clip/)
- [CLIP paper](https://arxiv.org/abs/2103.00020)
- [SugarCrepe paper](https://arxiv.org/abs/2306.14610)
- [SugarCrepe benchmark critique](https://arxiv.org/abs/2506.08227)
- [COCO dataset](https://cocodataset.org/)
