# Phase 1 Branch Execution Plan â€” Image Retrieval Baseline

## 1. Plan Metadata

| Field | Decision |
|---|---|
| Branch | `phase1-image-retrieval-baseline` |
| Parent branch | `main` |
| Phase | MMRA-P1 |
| Plan status | Ready for implementation |
| Primary study | Semantic text-to-image retrieval failure analysis |
| Secondary study | Image-to-text retrieval and SugarCrepe diagnostics |
| Search regime | Exact cosine-similarity ranking |
| Baseline encoder | Frozen OpenAI CLIP ViT-B/32 through Transformers |
| Development corpus | COCO 2017 validation images and captions |
| Diagnostic benchmark | SugarCrepe official snapshot |
| Approximate search | Explicitly deferred |
| Generation and RAG orchestration | Explicitly deferred |

This document translates the Phase 1 research specification into an implementation sequence for the current branch. It deliberately defines behavior, evidence, interfaces, checkpoints, and completion gates without fixing the final Python package layout. Project structure will be designed separately after this plan is accepted.

Companion design documents:

- [Phase 1 Data and Experiment Contracts](./data_and_experiment_contracts.md)
- [Phase 1 uv Project Structure](./uv_project_structure.md)

## 2. Branch Objective

Build a reproducible multimodal retrieval baseline with semantic relevance judgments, then use it to characterize perceptual, compositional, and embedding-geometric failure modes.

The branch is successful only when another person can prepare the benchmark inputs, generate the same frozen-model embeddings, reproduce clean metrics, rerun controlled perturbations, inspect per-query failures, regenerate figures, and understand what failed and why.

The branch is not successful merely because it can return visually similar images.

## 3. Repository Guardrails

### 3.1 Files excluded from Phase 1 commits

The following existing working-tree changes are user-owned and must remain outside all Phase 1 commits unless the user later says otherwise:

- `main.py`;
- `docs/graduate_multimodal_rag_and_ir_course.md`.

Before every commit, inspect the staged file list and confirm neither path is staged.

### 3.2 Data policy

- Raw COCO and SugarCrepe assets remain under `data/` and are not committed.
- Generated embeddings, rankings, plots, and reports must be separated into reproducible artifacts and intentionally selected publication artifacts.
- Large binary outputs must not enter Git by accident.
- Every generated artifact must identify the configuration and source data snapshot that produced it.

### 3.3 Scope discipline

Do not add LangChain pipelines, vector databases, FAISS or HNSW, answer generation, MLLM prompting, video retrieval, product UI, model fine-tuning, or multiple-model leaderboards during this branch. These additions would make failure attribution harder before the representation baseline is understood.

## 4. Frozen Decisions

### ADR-P1-001 â€” Exact retrieval before approximate retrieval

**Decision:** Use exact matrix-based cosine similarity for all Phase 1 retrieval results.

**Rationale:** Approximate nearest-neighbor search introduces index recall, hyperparameters, and implementation-specific errors. Exact search keeps failures attributable to the model, data, metric, or relevance judgments.

### ADR-P1-002 â€” COCO validation corpus

**Decision:** Use 5,000 images from `data/coco/images/val2017/` and 25,014 captions from `data/coco/annotations/captions_val2017.json`.

Each caption queries the image corpus with its associated image relevant. Each image queries the caption corpus with all attached captions relevant.

This is a controlled development benchmark, not automatically the Karpathy 5K test split. Reports must not claim direct comparability with papers using another split or preprocessing protocol.

### ADR-P1-003 â€” SugarCrepe compositional diagnostics

**Decision:** Evaluate `add_att`, `add_obj`, `replace_att`, `replace_obj`, `replace_rel`, `swap_att`, and `swap_obj` independently.

SugarCrepe is a diagnostic stress test, not a substitute for COCO retrieval. Aggregate accuracy must include category-level results and controls.

### ADR-P1-004 â€” Single frozen encoder baseline

**Decision:** Start with OpenAI CLIP ViT-B/32 loaded through Transformers.

Use inference mode, disable gradients, freeze weights, retain official preprocessing, L2-normalize embeddings, and record model, revision, tokenizer, and processor metadata. A SigLIP comparison is deferred until the full baseline report is complete.

### ADR-P1-005 â€” Similarity contract

**Decision:** Retrieval score is the dot product of unit-normalized embeddings. Ranking must be deterministic and define stable tie-breaking.

### ADR-P1-006 â€” Reproducibility over throughput

**Decision:** Correctness and inspectability take precedence over maximum speed. Batching and GPU inference must preserve identifiers, ordering, metadata, recoverability, and manifest alignment.

## 5. Open Decisions

| ID | Decision | Required evidence | Deadline |
|---|---|---|---|
| OD-P1-001 | In-memory versus chunked similarity | Peak memory and timing | Before full COCO evaluation |
| OD-P1-002 | Embedding artifact format | Fidelity, metadata, load time | Before full extraction |
| OD-P1-003 | Bootstrap replicate count | Interval stability and runtime | Before final metrics |
| OD-P1-004 | Perturbation severity grids | Visual audit and pilot response | Before full sweep |
| OD-P1-005 | Manual audit sample size | Failure volume and coverage | Before report writing |
| OD-P1-006 | Publication artifact retention | Size and reproducibility value | Before branch cleanup |

Each resolution must be recorded in the experiment log or report rather than silently embedded in code.

## 6. Scientific Success Criteria

Phase 1 must answer what clean retrieval performance is, which perturbations and compositional categories fail, whether margin and neighborhood stability predict failure, whether hubs concentrate errors, and which apparent failures reflect benchmark ambiguity.

## 7. Execution Strategy

Implementation proceeds through ten work packages. A package is complete only when its validation gate passes.

## 8. WP0 â€” Branch and Experiment Hygiene

### Purpose

Prevent accidental data commits, mixed experiments, and contamination from unrelated working-tree files.

### Tasks

- Confirm the active branch and ignored benchmark directories.
- Define run identifiers and artifact classes.
- Define the minimum run manifest.
- Make dirty Git state visible.
- Add an explicit staging checklist for excluded files and large binaries.

### Minimum run manifest

Capture the run ID and timestamp; Git commit and dirty state; model and resolved revision; processor and tokenizer; Python, PyTorch, Transformers, CUDA, and driver versions; device, dtype, and batch size; dataset fingerprints and sample counts; seeds; task direction; perturbation and severity; metric configuration; and output locations.

### Gate G0

- A dry-run manifest can be produced.
- Dirty state is visible rather than hidden.
- Raw data and large outputs cannot be staged through the normal workflow.
- The two user-owned files remain untouched.

## 9. WP1 â€” Dataset Audit and Canonical Manifests

### COCO tasks

- Parse captions and build image and caption records keyed by source IDs.
- Preserve exact text and image-caption relationships.
- Verify every referenced image exists and is readable.
- Detect duplicate IDs, duplicate paths, missing text, and invalid relationships.
- Record image dimensions and integrity status.
- Produce deterministic ordering and source fingerprints.

### SugarCrepe tasks

- Parse all seven category files.
- Preserve query images, positive captions, negative captions, category labels, and source IDs.
- Resolve required images against the selected COCO source.
- Report unresolved or repeated examples without silently dropping them.

### Required outputs

- dataset audit summary;
- canonical image, caption, and SugarCrepe records;
- validation error report;
- deterministic fingerprints.

### Gate G1

- COCO contains exactly 5,000 usable images unless exclusions are documented.
- Caption count reconciles with the source audit.
- Every retained record has a stable ID.
- No unresolved SugarCrepe record is silently omitted.
- Rebuilding yields identical ordering and fingerprints.

## 10. WP2 â€” Frozen Encoder Contract

### Tasks

- Load an explicit model and processor identifier and capture the resolved revision.
- Put the model in evaluation mode and disable gradients.
- Define batched image and text encoding behavior.
- Define device transfer, dtype, output shape, and normalization guarantees.
- Preserve sample order across batches.
- Detect NaN, infinity, zero norm, and malformed outputs.
- Support a CPU smoke test even when full runs use CUDA.

### Contract assertions

- Image and text embedding dimensions match.
- Every output is finite and has the expected shape.
- Every normalized embedding has norm approximately one.
- Repeated encoding agrees within a declared tolerance.
- Batch-size changes neither reorder samples nor materially change embeddings.

### Gate G2

- A small image/text fixture passes on CPU and available CUDA.
- Model, processor, device, dtype, and revision metadata are captured.
- No training state or gradients are introduced.

## 11. WP3 â€” Metric and Ranking Oracle

### Tasks

- Define exact cosine ranking and stable ties.
- Define text-to-image semantic relevance with a multimodal judge and image-to-text multi-relevance.
- Keep metric logic independent of model and COCO parsing.
- Validate every metric on hand-computable synthetic examples.
- Save per-query evidence before aggregation.
- Define denominator behavior for exclusions.

### Required metrics

- Recall@1, Recall@5, and Recall@10;
- median rank and mean rank;
- mean reciprocal rank;
- mean average precision for multiple relevant items;
- NDCG for multi-relevance analysis;
- top-1, best-relevant, and strongest-irrelevant scores;
- relevant-versus-irrelevant margin;
- top-k overlap for paired perturbations.

### Required fixtures

Cover rank-one relevance, relevance outside top-k, multiple relevant items, tied scores, invalid empty relevance, duplicate candidates, and deterministic repeated evaluation.

### Gate G3

- Fixtures match manual calculations.
- Tie behavior is deterministic.
- Saved per-query records reconstruct aggregate metrics.
- Metrics contain no COCO-specific assumptions.

## 12. WP4 â€” Full Embedding Extraction

### Tasks

- Pilot a deterministic subset and measure memory, throughput, and numerical behavior.
- Select a safe batch size with device-memory headroom.
- Encode all retained COCO images and captions.
- Persist embeddings with IDs, provenance, and checksums.
- Verify save-load fidelity and manifest row alignment.
- Record duration and peak device memory.
- Support safe restart without duplicate rows.

### Artifact contract

Every embedding artifact must identify model and revision, modality, dimension, dtype, normalization, ordered sample IDs, manifest fingerprint, extraction configuration, and checksum.

### Gate G4

- Every retained sample has exactly one aligned embedding.
- All values are finite.
- Save-load preserves values within tolerance.
- Re-encoding an audit subset agrees with stored values.

## 13. WP5 â€” Clean Exact-Retrieval Baseline

### Text-to-image

- Query with every retained caption and rank all retained images.
- Store top-k IDs, scores, ranks, and relevance.
- Compute aggregate metrics and grouped bootstrap confidence intervals.

### Image-to-text

- Query with every retained image and rank all captions.
- Treat all captions associated with the image as relevant.
- Preserve per-query ranking evidence and aggregate metrics.

### Controls

- Random ranking baseline.
- Shuffled image-caption association baseline.
- Duplicate-query determinism check.
- Independent brute-force cross-check on a subset.
- Visual audit of successes, near misses, and failures.

### Gate G5

- Both directions complete without silent exclusions.
- Stored embeddings reproduce the results.
- Every score includes query counts and uncertainty.
- Random and shuffled controls perform materially below the model.
- Manual inspection verifies file, caption, and relevance alignment.

## 14. WP6 â€” SugarCrepe Diagnostics

### Tasks

- Encode each unique image once and positive/negative captions under one protocol.
- Compare image-positive and image-negative similarity.
- Record ties, margins, exclusions, and provenance.
- Report category-level accuracy and confidence intervals.
- Inspect high-confidence incorrect predictions.
- Add valid lexical or image-blind controls.
- Separate unresolved benchmark examples from model errors.

### Gate G6

- All seven categories are reported independently.
- Positive and negative semantics are verified.
- Ties and exclusions remain visible.
- Aggregate performance is never shown without category results.
- High-margin errors receive manual review.

## 15. WP7 â€” Controlled Perturbation Study

### Image perturbations

- brightness and contrast;
- Gaussian blur;
- additive noise;
- JPEG compression;
- partial occlusion;
- crop and resize;
- resolution degradation;
- optional desaturation as a semantics-preserving control.

### Text perturbations

- attribute, object, relation, and count changes;
- negation insertion or removal;
- relation-changing word order;
- benign paraphrase controls;
- punctuation and casing controls.

### Severity protocol

- Include clean severity zero and at least three non-zero levels for continuous perturbations.
- Audit samples before a full sweep.
- Distinguish semantics-preserving, semantics-changing, and destructive transformations.
- Preserve paired query IDs across severities.

### Per-query measurements

- relevant rank and Recall@k transition;
- top-1 identity change;
- top-k neighborhood overlap;
- embedding displacement;
- top-1 score and relevance-margin change;
- first severity at failure.

### Gate G7

- Transformations are deterministic from recorded configuration and seed.
- Severity zero reproduces the baseline.
- Pilot audits confirm intended semantics.
- Paired IDs survive every severity.
- Failure curves include uncertainty and counts.

## 16. WP8 â€” Embedding Geometry Diagnostics

### Analyses

- within-modality and cross-modal similarity distributions;
- raw embedding norm and coordinate statistics;
- covariance or singular-value spectrum and effective rank;
- local density and k-occurrence hubness;
- score margin and top-1 versus top-2 gap;
- clean-to-perturbed displacement;
- neighborhood overlap and rank stability;
- association between these variables and correctness.

Compare the predictive value of top-1 similarity, relevance margin, top-two gap, local density, retrieved-candidate hubness, and mild-perturbation stability. Start with interpretable statistical models and do not infer causality from correlation.

PCA may summarize variance. UMAP and t-SNE are qualitative aids only and cannot serve as primary evidence for cluster or manifold claims.

### Gate G8

- Geometry definitions and input sets are explicit.
- Predictive comparisons use held-out or cross-validated estimates where appropriate.
- Qualitative projections remain separate from quantitative evidence.
- At least one geometry variable is tested against failure with uncertainty.

## 17. WP9 â€” Failure Taxonomy and Audit

### Initial taxonomy

- attribute, object, relation, count, and negation confusion;
- visual near-duplicate confusion;
- background or text shortcut;
- retrieval-hub false positive;
- occlusion, resolution, or blur sensitivity;
- ambiguous query or incomplete relevance labels;
- annotation mismatch or corrupted input;
- uncategorized.

### Sampling

Audit clean failures, perturbation-induced failures, high-confidence failures, low-margin successes, hub-mediated failures, every SugarCrepe category, and suspected labeling failures.

Each record preserves the query, expected item, retrieved candidates, scores, one or more labels, an evidence note, and annotator confidence. Benchmark ambiguity remains separate from model error.

### Gate G9

- Sampling is stratified rather than convenient.
- Every record has evidence and confidence.
- Taxonomy counts reconcile with audited records.
- Representative examples are report-ready.

## 18. WP10 â€” Report and Branch Closeout

### Required report sections

1. Problem and research questions.
2. Dataset protocol and limitations.
3. Model and preprocessing protocol.
4. Retrieval and metric definitions.
5. Clean COCO baseline.
6. SugarCrepe results.
7. Perturbation robustness.
8. Geometry and hubness.
9. Failure taxonomy and case studies.
10. Threats to validity.
11. Reproduction instructions.
12. Conclusions and Phase 2 handoff.

### Gate G10

- Every headline claim maps to auditable evidence.
- A clean checkout with prepared data reproduces principal results.
- Observations, interpretations, and hypotheses are distinguished.
- No ANN, generation, or orchestration result is implied.
- The branch is ready for user review before merge.

## 19. Jira-Style Delivery Backlog

### MMRA-101 â€” Experiment provenance

**Story:** As a research engineer, I want every run tied to code, model, data, and environment state so results can be audited.

**Acceptance criteria:** Complete manifest fields, dirty-state recording, fingerprints, and deterministic serialization.

**Done:** Gate G0 passes and all later experiments consume the manifest contract.

### MMRA-102 â€” Benchmark manifests

**Story:** As an evaluator, I want canonical COCO and SugarCrepe records so sample identity and relevance are unambiguous.

**Acceptance criteria:** Sources are audited, relationships preserved, invalid records reported, and rebuild fingerprints match.

**Done:** Gate G1 passes with an audit summary.

### MMRA-103 â€” Frozen encoder contract

**Story:** As an experimenter, I want one image/text encoding path so retrieval differences are not caused by inconsistent preprocessing.

**Acceptance criteria:** CPU and CUDA smoke tests pass; outputs are finite, normalized, aligned, and reproducible within tolerance.

**Done:** Gate G2 passes.

### MMRA-104 â€” Exact ranking and metrics

**Story:** As a researcher, I want hand-verified metrics so reported scores are trustworthy.

**Acceptance criteria:** All metric fixtures, multi-relevance cases, and tie cases match manual results; aggregates reconstruct from per-query data.

**Done:** Gate G3 passes.

### MMRA-105 â€” Canonical embeddings

**Story:** As an experimenter, I want reusable clean embeddings so analyses do not repeatedly encode the corpus.

**Acceptance criteria:** Each retained sample has one aligned artifact row with provenance, checksum, and round-trip verification.

**Done:** Gate G4 passes.

### MMRA-106 â€” Clean retrieval baseline

**Story:** As a reviewer, I want exact results in both directions so degradation has a valid reference.

**Acceptance criteria:** Required metrics, confidence intervals, per-query rankings, and sanity controls are complete.

**Done:** Gate G5 passes.

### MMRA-107 â€” Compositional evaluation

**Story:** As a vision researcher, I want category-level SugarCrepe results so aggregate scores do not conceal failure.

**Acceptance criteria:** All categories include margins, ties, exclusions, uncertainty, controls, and reviewed high-margin errors.

**Done:** Gate G6 passes.

### MMRA-108 â€” Perturbation robustness

**Story:** As a model analyst, I want paired severity experiments so I can identify how and when retrieval fails.

**Acceptance criteria:** Perturbations are deterministic and audited; clean equivalence and paired rank, margin, and neighborhood effects are demonstrated.

**Done:** Gate G7 passes.

### MMRA-109 â€” Geometry diagnostics

**Story:** As a research engineer, I want interpretable geometry measures so failure can be connected to measurable representation properties.

**Acceptance criteria:** Hubness, density, spectrum, margin, and stability are documented and compared with uncertainty.

**Done:** Gate G8 passes.

### MMRA-110 â€” Failure atlas

**Story:** As a reviewer, I want a stratified evidence-backed taxonomy so weaknesses are understandable beyond aggregate scores.

**Acceptance criteria:** Required strata are covered; each record includes labels, evidence, confidence, and model-versus-benchmark attribution.

**Done:** Gate G9 passes.

### MMRA-111 â€” Phase 1 report

**Story:** As a hiring manager or research reviewer, I want a reproducible report so I can assess engineering and scientific reasoning.

**Acceptance criteria:** Claims are traceable, methods and limitations are explicit, and documented reproduction regenerates principal results.

**Done:** Gate G10 passes.

### MMRA-112 â€” Phase 2 readiness

**Story:** As the project owner, I want an evidence-based handoff so ANN indexing is introduced only after exact retrieval is understood.

**Acceptance criteria:** Oracle rankings, stable IDs, reusable embeddings, and known limitations are enumerated.

**Done:** Phase 1 is approved for merge.

## 20. Validation Ladder

| Level | Validation | Main failure caught |
|---|---|---|
| V0 | Configuration and manifest checks | Missing provenance and accidental defaults |
| V1 | Synthetic unit tests | Metric, ranking, relevance, normalization errors |
| V2 | Tiny real-data smoke test | Processor, loader, tokenizer, device errors |
| V3 | Deterministic subset integration | Ordering, batching, persistence, resume errors |
| V4 | Full clean COCO run | Scale, memory, alignment, aggregate errors |
| V5 | SugarCrepe run | Benchmark interpretation and pair ordering |
| V6 | Perturbation pilot | Invalid severity or semantic assumptions |
| V7 | Full failure and geometry studies | Scientific and statistical errors |
| V8 | Documented reproduction | Hidden state and irreproducibility |

No full benchmark run should compensate for missing lower-level validation.

## 21. Statistical Analysis Plan

- Treat the query as the primary reporting unit.
- Account for image-level grouping when multiple captions share an image.
- Report confidence intervals and sample counts for principal metrics and subgroups.
- Use paired clean-versus-perturbed comparisons.
- Distinguish preregistered hypotheses from exploratory findings.
- Disclose or control multiple-comparison risk.
- Report effect sizes, not only significance.
- Avoid over-interpreting small category differences with overlapping uncertainty.

## 22. Artifact Contract

Every experiment family produces:

1. exact configuration and provenance;
2. per-query rankings, scores, labels, and exclusions;
3. aggregate metrics, uncertainty, and subgroup counts;
4. regenerable plots, tables, and qualitative panels.

Presentation outputs are never the sole source of truth.

## 23. Proposed Commit Sequence

The user will commit and push. Keep implementation changes reviewable in approximately this order:

1. `docs: add phase 1 branch execution plan`
2. `test: define dataset and metric contracts`
3. `feat: add benchmark manifest validation`
4. `feat: add frozen multimodal encoder baseline`
5. `feat: add exact retrieval evaluation`
6. `feat: add embedding extraction and provenance`
7. `eval: record clean coco baseline protocol`
8. `eval: add sugarcrepe diagnostics`
9. `eval: add controlled perturbation study`
10. `analysis: add embedding geometry diagnostics`
11. `analysis: add failure taxonomy workflow`
12. `docs: publish phase 1 findings and reproduction guide`

Before each commit, inspect status and staged names, confirm excluded files and data are absent, run the appropriate validation level, and record known limitations.

## 24. Milestones

### M1 â€” Trusted inputs

WP0 and WP1. Ends when manifests and provenance are deterministic.

### M2 â€” Trusted retrieval core

WP2 through WP4. Ends when model outputs, ranking, metrics, and persisted embeddings satisfy their contracts.

### M3 â€” Baseline evidence

WP5 and WP6. Ends when clean COCO and SugarCrepe results are reproducible and audited.

### M4 â€” Failure experiments

WP7 through WP9. Ends when perturbation, geometry, and taxonomy analyses answer the research questions.

### M5 â€” Research artifact

WP10. Ends when the report, reproduction path, and Phase 2 handoff pass review.

## 25. Branch Definition of Ready

Implementation may begin when:

- `phase1-image-retrieval-baseline` is active;
- COCO and SugarCrepe inputs are locally available;
- `uv sync` succeeds;
- PyTorch sees the intended CUDA device;
- the research plan and this execution plan are accepted;
- excluded user files are identified;
- scope exclusions are understood.

The current branch appears to satisfy these prerequisites, subject to one final pre-implementation environment check.

## 26. Branch Definition of Done

### Engineering

- Dataset, encoding, ranking, metric, and artifact contracts pass validation.
- Principal workflows are deterministic or document unavoidable tolerance.
- Errors and exclusions fail visibly.
- Full results regenerate from documented commands.
- Raw data and unintended large artifacts remain outside Git.

### Scientific

- Clean retrieval exists in both directions.
- SugarCrepe results are category-specific.
- Perturbation effects are paired and severity-aware.
- Geometry claims are quantitative and uncertainty-aware.
- Failure examples are stratified and audited.
- Benchmark ambiguity is not mislabeled as model error.

### Documentation

- The exact method and protocol are documented.
- Run provenance is available.
- Tables and figures map to machine-readable evidence.
- Threats to validity and non-claims are explicit.
- Phase 2 receives a stable exact-search oracle and reusable embeddings.

### Git hygiene

- Only Phase 1-related files are included.
- `main.py` is not included.
- `docs/graduate_multimodal_rag_and_ir_course.md` is not included.
- No secrets, raw data, caches, or accidental binaries are included.
- The user reviews the final diff before merge.

## 27. Immediate Next Actions

After this plan is accepted:

1. Perform the final environment and data audit.
2. Define canonical data records and run provenance contracts.
3. Write metric and ranking fixtures before full model work.
4. Validate a tiny frozen-CLIP encoding path.
5. Run a deterministic subset end to end.
6. Review subset evidence before full COCO extraction.

The first implementation checkpoint is a trusted deterministic subset experimentâ€”not a polished demo and not a full benchmark run.
