# Phase 5 — Video Retrieval and Temporal Failure Study

## 1. Phase Summary

**Phase identifier:** MMRA-P5  
**Working title:** Temporal Failure Modes in Multimodal Video Retrieval  
**Status:** Blocked on Phase 4  
**Primary concern:** Temporal representation and evidence selection  
**Initial task:** Text-to-video retrieval  
**Secondary task:** Video-to-text retrieval  
**Phase gate:** Image-phase methods extend to video with temporal failures isolated and explained

Phase 5 extends the established image retrieval, ANN, taxonomy, and evidence-intervention framework to short video clips. It does not restart the project around a new application. The scientific question is which new failures arise because evidence is distributed over time.

## 2. Research Objective

Determine how frame sampling, temporal aggregation, clip boundaries, event ordering, camera motion, and identity continuity affect multimodal video retrieval. Separate failures caused by sampling from failures caused by the representation model and search system.

## 3. Primary Research Question

> Which temporal and perceptual factors cause video retrieval to fail, and how much of that failure is attributable to sampling, aggregation, representation, or approximate search?

## 4. Secondary Research Questions

1. How many sampled frames are sufficient for short-clip retrieval?
2. When does a single keyframe perform as well as a temporal representation?
3. Which queries require motion or event order rather than static appearance?
4. How sensitive is retrieval to temporal-window boundaries?
5. Do uniform, center, random, and motion-aware sampling fail differently?
6. Does mean pooling erase brief but answer-critical events?
7. How do shot changes and camera motion affect embedding stability?
8. Can the system distinguish the same objects performing different actions?
9. Does temporal reversal change retrieval when it should?
10. Do ANN errors interact with clip length or representation type?
11. Which Phase 3 taxonomy categories transfer directly, and which require temporal extensions?
12. How should retrieved video evidence be localized for later generation analysis?

## 5. Preregistered Hypotheses

- **H1:** Static keyframes will be competitive on appearance-dominated queries but fail on motion and order-sensitive queries.
- **H2:** Uniform sampling will miss brief events more often than motion-aware or denser sampling.
- **H3:** Mean pooling will suppress short discriminative events and produce generic scene retrieval.
- **H4:** Temporal-window boundary shifts will cause larger errors when answer-critical evidence occurs near the boundary.
- **H5:** Reversal and shuffled-frame controls will expose models relying primarily on static content.
- **H6:** Camera motion and shot changes will reduce neighborhood stability independently of semantic content.
- **H7:** ANN approximation errors will be amplified for low-margin pooled clip embeddings.

## 6. Scope

### In scope

- short annotated videos;
- text-to-video and video-to-text retrieval;
- exact search as the primary oracle;
- selected Phase 2 ANN operating point;
- multiple frame-sampling policies;
- static and temporally aware representation baselines;
- controlled temporal perturbations;
- event- and motion-sensitive hard subsets;
- temporal failure taxonomy;
- clip-level and selected segment-level evidence analysis.

### Out of scope

- long-form movie retrieval;
- audio retrieval unless adopted in a later extension;
- video generation;
- online streaming systems;
- action-policy learning;
- world-model training;
- dense video caption generation;
- full-scale production transcoding.

### 6.1 Planned library and tool set

The authoritative dependency register is the [library master list](../library_master_list.md).

**Required for Phase 5**

- av for timestamp-aware video decoding through PyAV;
- opencv-python-headless when optical flow, motion analysis, or classical frame operations begin;
- the FFmpeg executable for probing, normalization, and debugging;
- torch, torchvision, transformers, numpy, pandas, and pyarrow inherited from earlier phases.

**Recommended**

- einops for readable frame and clip tensor rearrangement.

**Optional after compatibility review**

- decord as an alternative high-throughput decoder.

PyAV owns the canonical timestamp and frame-selection path. OpenCV supports classical image and motion operations. Experiments must not switch silently between decoder implementations.

Do not install opencv-python and opencv-python-headless together.

## 7. Benchmark Strategy

MSR-VTT is the primary candidate because it was introduced as a large video-description benchmark and supports video-language evaluation. Final selection requires:

- license and access review;
- stable split policy;
- clip and caption counts;
- duplicate analysis;
- duration distribution;
- action and scene coverage;
- feasibility of storing decoded or sampled representations;
- known evaluation conventions.

A smaller frozen subset should be used for protocol development. The final evaluation split must remain fixed, and any curated temporal-hard subset must be reported separately from population metrics.

## 8. Query and Clip Strata

Required strata include:

- static object or scene queries;
- appearance plus attribute queries;
- action queries;
- direction or trajectory queries;
- event-order queries;
- brief-event queries;
- multi-shot clips;
- high-camera-motion clips;
- repeated-object or identity-continuity clips;
- visually similar clips with different actions;
- same action with different objects or contexts.

## 9. Representation Baselines

### R1 — Single center frame

Tests how far static appearance alone can go.

### R2 — Uniform multi-frame mean pooling

Provides a simple, transparent aggregation baseline.

### R3 — Uniform multi-frame max or attention-free alternative

Tests whether brief evidence is hidden by averaging.

### R4 — Motion-aware or change-aware sampling

Tests whether sample allocation improves retrieval without changing the encoder.

### R5 — Temporally aware clip encoder

Introduced only after static baselines are stable. Model complexity must be justified by improvements on motion- or order-sensitive strata.

All representations require immutable model revision, frame preprocessing, sampling policy, frame count, temporal positions, aggregation rule, and output normalization.

## 10. Temporal Perturbations

| Perturbation | Purpose | Semantic policy |
|---|---|---|
| Window shift | Test boundary sensitivity | Preserve only if event remains visible |
| Window truncation | Remove context or event tail | May change answerability |
| Frame thinning | Test sparse sampling | Preserve source semantics |
| Frame duplication | Test duration bias | Preserve event identity |
| Frame shuffle | Test order sensitivity | Change order semantics |
| Temporal reversal | Test directional and causal sensitivity | Often changes semantics |
| Speed change | Test motion-rate sensitivity | Usually preserves action identity |
| Shot insertion | Add unrelated temporal distractor | Preserve target with distraction |
| Freeze frame | Remove motion while preserving appearance | Changes motion evidence |
| Brief-event insertion | Test rare-event representation | Adds answer-critical evidence |

Every temporal transform must record whether the task label remains valid.

## 11. Experiment Matrix

### P5-E1 — Static versus temporal baseline

Compare center-frame, multi-frame pooling, and temporal encoding on the same clips and queries.

### P5-E2 — Frame-count scaling

Vary sampled frame count and report quality, compute, and storage.

### P5-E3 — Sampling-policy comparison

Compare uniform, random, center-biased, and motion-aware policies under matched frame budgets.

### P5-E4 — Boundary sensitivity

Shift and truncate windows around answer-critical events.

### P5-E5 — Order and motion controls

Evaluate shuffled, reversed, speed-changed, and frozen-frame clips by query type.

### P5-E6 — Temporal hard negatives

Insert or retrieve clips with the same objects and scene but different action, direction, role, or event order.

### P5-E7 — Geometry and stability

Measure clip-embedding drift, neighborhood overlap, hubness, and margin under temporal interventions.

### P5-E8 — ANN propagation

Compare exact and ANN retrieval by clip length, representation, and query stratum.

### P5-E9 — Temporal failure audit

Extend Phase 3 labels and annotate a stratified sample with visible temporal evidence.

## 12. Metrics

### Retrieval metrics

- Recall@1, Recall@5, and Recall@10;
- mean reciprocal rank;
- median rank;
- nDCG where graded relevance is available;
- performance by temporal query stratum.

### Temporal robustness metrics

- rank shift under temporal perturbation;
- top-k neighborhood overlap;
- clip-embedding cosine drift;
- first-failure frame budget;
- boundary-shift sensitivity;
- order-control accuracy delta;
- brief-event retrieval rate.

### Efficiency metrics

- decode and sampling time;
- encoder time per clip;
- frames processed per clip;
- representation storage;
- query latency;
- ANN index recall and tail latency.

### Localization metrics

If temporal evidence windows are annotated:

- evidence-window recall;
- temporal intersection over union;
- answer-critical event coverage;
- retrieved-window redundancy.

## 13. Required Outputs

1. Video dataset decision record and manifest.
2. Clip metadata and duration analysis.
3. Query-stratum annotation.
4. Frame-sampling specification.
5. Static and temporal model cards.
6. Static-versus-temporal baseline table.
7. Frame-budget quality-compute curves.
8. Temporal perturbation results.
9. Motion- and order-sensitive hard-negative analysis.
10. Geometry and ANN propagation analysis.
11. Temporal failure taxonomy extension.
12. Video retrieval atlas and Phase 5 report.

## 14. Validity and Resource Threats

| Threat | Mitigation |
|---|---|
| Video decoding differences | Freeze decoder, timestamps, and frame-selection semantics |
| Captions describe only part of clip | Annotate evidence windows for audit subset |
| Frame count confounds model type | Compare under matched frame budgets |
| Temporal model has larger capacity | Separate architecture benefit from temporal-information benefit |
| Random sampling variance | Persist sampled timestamps and repeat selected runs |
| Mean pooling length bias | Normalize aggregation and analyze duration strata |
| Storage and compute dominate scope | Start with frozen subset and explicit resource gate |
| Dataset favors static recognition | Report action and order-sensitive strata separately |
| Temporal perturbation changes label | Validate label preservation per transform |

## 15. Jira-Style Epic

**Epic key:** MMRA-5  
**Epic name:** Extend the retrieval failure atlas to temporal video evidence

### User story

**As a** multimodal retrieval researcher,  
**I want** controlled comparisons of video sampling, aggregation, temporal encoding, and ANN retrieval,  
**so that** I can identify failures caused specifically by time-distributed evidence rather than static appearance.

### Dependencies

- Phase 4 exit gate;
- reusable metric and provenance concepts from earlier phases;
- approved video dataset access;
- storage and decoding budget;
- at least one static and one temporal representation candidate;
- temporal-hard query strata.

## 16. Acceptance Criteria

### AC1 — Frozen video manifest

Every clip, caption, split, duration, and asset checksum is represented by a stable identifier.

### AC2 — Sampling provenance

Every representation records exact sampled timestamps or frame indices, decoder policy, frame count, and seed.

### AC3 — Static baseline

A center-frame or equivalent static baseline is reported before temporal-model claims are made.

### AC4 — Matched frame budgets

Sampling policies are compared under matched frame-count or compute budgets.

### AC5 — Temporal strata

Results separate static, action, motion, brief-event, and order-sensitive queries.

### AC6 — Label-validity policy

Every temporal perturbation documents whether semantics and relevance labels are preserved.

### AC7 — Boundary analysis

Window-shift or truncation results quantify sensitivity to event position.

### AC8 — Order control

Shuffled or reversed controls are included for queries whose semantics depend on order.

### AC9 — Efficiency reporting

Quality claims include frame count, encoding cost, representation storage, and retrieval latency.

### AC10 — ANN separation

Video semantic recall and ANN index recall are reported separately.

### AC11 — Temporal audit

A stratified failure sample is reviewed with access to the relevant temporal evidence rather than thumbnails alone.

### AC12 — Reuse

Metric definitions, manifests, taxonomy inheritance, and provenance concepts reuse earlier phases unless a documented temporal requirement forces change.

### AC13 — Scope compliance

The phase does not require audio, long-video generation, policy learning, or a separate unrelated video application.

## 17. Work Breakdown

| Story key | Story | Output |
|---|---|---|
| MMRA-501 | Select and audit video benchmark | Dataset decision record |
| MMRA-502 | Freeze video manifest and strata | Evaluation manifest |
| MMRA-503 | Define decoder and sampling contract | Sampling specification |
| MMRA-504 | Establish static baseline | Center-frame results |
| MMRA-505 | Establish pooled multi-frame baseline | Aggregation results |
| MMRA-506 | Evaluate temporal encoder | Temporal-model results |
| MMRA-507 | Run frame-budget and sampling study | Quality-compute curves |
| MMRA-508 | Run boundary and temporal controls | Robustness results |
| MMRA-509 | Run temporal hard-negative study | Compositional video results |
| MMRA-510 | Analyze geometry and ANN propagation | Systems analysis |
| MMRA-511 | Extend taxonomy and audit failures | Video failure corpus |
| MMRA-512 | Write Phase 5 report | Final video report |

## 18. Definition of Ready

- Phase 4 exit gate has passed.
- Video dataset access and licensing are confirmed.
- Storage, decode, and compute budgets are approved.
- Static and temporal baseline definitions are frozen.
- Sampling and timestamp semantics are specified.
- Query strata and temporal perturbation validity rules are reviewed.
- Required outputs can be produced without restructuring earlier phases.

## 19. Definition of Done

- all acceptance criteria pass;
- static and temporal baselines are reproducible;
- sampling timestamps and clip provenance are complete;
- frame-budget, boundary, order, motion, and hard-negative effects are reported;
- quality claims include compute and storage;
- temporal and ANN failures are separated;
- the taxonomy identifies new temporal categories without discarding earlier labels;
- failure examples show the relevant temporal interval;
- supported and unsupported hypotheses are included;
- the final report explains when temporal modeling is necessary and when static retrieval is sufficient.

## 20. Final Program Exit

The full planning program is complete when the project can tell a coherent causal story:

1. which semantic distinctions the representation loses;
2. which additional errors ANN search introduces;
3. how those failures are diagnosed reliably;
4. how retrieved evidence changes generated answers;
5. which new failure modes appear when evidence is temporal.

## 21. Planning Reference

- [MSR-VTT dataset paper page](https://www.microsoft.com/en-us/research/?p=238188)
