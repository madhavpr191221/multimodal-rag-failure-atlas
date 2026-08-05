# Phase 3  -  Failure Taxonomy and Evidence Browser

## 1. Phase Summary

**Phase identifier:** MMRA-P3  
**Working title:** A Reproducible Taxonomy of Multimodal Retrieval Failures  
**Status:** Blocked on Phases 1 and 2  
**Primary concern:** Error interpretation and auditability  
**Phase gate:** Failure labels are operational, reliable, traceable, and explorable

Phase 3 transforms raw rankings and metrics into a defensible failure-analysis corpus. It develops an operational taxonomy, annotation protocol, adjudication process, and evidence browser. The browser is a research instrument, not the primary scientific contribution.

## 2. Research Objective

Create a failure taxonomy that distinguishes:

- representation failure;
- approximate-search failure;
- query ambiguity;
- relevance-judgment failure;
- perceptual and compositional subtypes;
- corpus bias and hubness;
- pipeline or data-integrity errors.

Determine whether trained annotators can apply the taxonomy consistently and whether quantitative signals can help prioritize review without replacing human judgment.

## 3. Research Questions

1. Which failure categories are mutually distinguishable in practice - 
2. Which examples require multiple contributing labels - 
3. How often are apparent model failures actually annotation failures - 
4. How reliable are labels across annotators - 
5. Which categories correlate with margin, hubness, perturbation, or ANN disagreement - 
6. Can high-confidence failures be prioritized automatically - 
7. Does viewing exact and ANN rankings change the assigned diagnosis - 
8. Which visual evidence is necessary for an auditor to justify a label - 
9. How should ambiguous or genuinely multi-relevant queries be represented - 
10. Which failure categories recur across clean, perturbed, and approximate retrieval - 

## 4. Taxonomy Design Principles

- Categories must be operational rather than impressionistic.
- Primary cause and contributing factors must be separate fields.
- Unknown and insufficient-evidence labels must be permitted.
- Annotation error must not be forced into a model-failure category.
- Taxonomy revisions must be versioned.
- Examples used to define a category must not all come from one perturbation.
- Annotators must record evidence, not only labels.
- Browser presentation must not reveal a preferred diagnosis before annotation.

## 5. Proposed Taxonomy

### A. Representation failures

- attribute mismatch;
- count mismatch;
- spatial-relation mismatch;
- subject-object or role reversal;
- action mismatch;
- fine-grained category confusion;
- negation failure;
- text or symbol recognition failure;
- background or context shortcut;
- visually similar but semantically different retrieval;
- semantically related but task-irrelevant retrieval.

### B. Perceptual robustness failures

- blur sensitivity;
- crop sensitivity;
- occlusion sensitivity;
- illumination sensitivity;
- color sensitivity;
- compression sensitivity;
- transformation removes essential evidence;
- perturbation pipeline artifact.

### C. Retrieval-system failures

- ANN miss with exact-search success;
- ANN rank displacement;
- unstable result across index builds;
- tie or numerical-order instability;
- configuration or normalization mismatch.

### D. Corpus and geometry failures

- generic-item hub;
- near-duplicate crowding;
- class-frequency dominance;
- dense-neighborhood ambiguity;
- insufficient corpus coverage;
- corpus contamination or mismatch.

### E. Query and judgment failures

- underspecified query;
- multiple defensible interpretations;
- incomplete relevance set;
- incorrect paired label;
- contradictory metadata;
- ambiguous visual evidence;
- no valid answer in corpus.

### F. Pipeline failures

- identifier mismatch;
- stale embedding;
- preprocessing mismatch;
- missing or corrupted asset;
- nondeterministic transform;
- manifest or split leakage.

## 6. Annotation Record

Every reviewed case must contain:

- case identifier;
- experiment and run identifiers;
- query and query modality;
- clean or perturbation provenance;
- expected relevant identifiers;
- exact top-k with scores;
- ANN top-k with scores when applicable;
- clean-query neighbors for perturbed cases;
- primary failure label;
- zero or more contributing labels;
- confidence level;
- ambiguity flag;
- annotation-quality flag;
- free-text evidence rationale;
- annotator identifier;
- taxonomy version;
- timestamp and adjudication status.

## 7. Sampling Strategy

The audit sample must be stratified rather than convenience-selected.

Required strata:

- ordinary successes;
- ordinary failures;
- high-similarity failures;
- low-margin successes;
- each perturbation family and severity band;
- each compositional category;
- hub-exposed and non-hub queries;
- exact-success and ANN-failure cases;
- model-disagreement cases if multiple encoders are later compared;
- suspected annotation errors.

The sampling report must state population sizes, sample sizes, inclusion probabilities, and any oversampling.

## 8. Annotation Procedure

1. Train annotators on definitions and boundary examples.
2. Run a pilot annotation batch.
3. Review disagreements and revise definitions before the main batch.
4. Freeze taxonomy version for the main reliability sample.
5. Blind annotators to other annotators and optional model identity.
6. Require evidence rationale for failures.
7. Calculate agreement on primary labels and broader families.
8. Adjudicate disagreements using a recorded protocol.
9. Preserve pre-adjudication labels.
10. Reopen taxonomy design only through a versioned change decision.

## 9. Reliability Analysis

- raw agreement;
- agreement after collapsing to parent families;
- Cohen kappa for two annotators or an appropriate multi-rater alternative;
- per-category precision of annotation relative to adjudication;
- confusion matrix between failure categories;
- abstention and insufficient-evidence rates;
- agreement stratified by confidence and example difficulty.

Agreement statistics must be interpreted with category prevalence in mind. Low-frequency categories should not be declared reliable from a handful of examples.

## 10. Evidence Browser Requirements

The browser must support:

- filtering by phase, run, metric outcome, perturbation, taxonomy label, and confidence;
- side-by-side query and retrieved evidence;
- exact-versus-ANN comparison;
- clean-versus-perturbed comparison;
- ranked scores and margins;
- corpus-item frequency and hubness context;
- relevance and annotation status;
- a case permalink or stable case identifier;
- export of the filtered case list;
- prevention of silent data or taxonomy-version mixing.

The browser should favor auditability over visual novelty. It must never recompute hidden metrics differently from the report pipeline.

### 10.1 Image-query retrieval and judgment view

After the index-comparison table is stable, add an exploratory UI that allows a user to:

1. upload a query image;
2. encode it once with the same CLIP image encoder used for the corpus;
3. choose one or all saved index families;
4. choose `top_k`;
5. retrieve the top-k images from every selected index;
6. display scores, ranks, metadata, and source captions;
7. judge each unique query-image/result-image pair individually with the multimodal judge;
8. reuse one cached judgment when the same result appears in multiple indexes.

The judge must receive the uploaded query image and exactly one retrieved image per request. It returns grade 0, 1, or 2 plus a short reason. Dataset captions may be displayed as evidence but must not be supplied as a substitute for either image.

This UI is an inspection tool. Uploaded ad hoc queries must not be mixed into the canonical benchmark table unless they are added to a versioned query manifest and evaluated under the same fixed protocol.

### 10.2 Planned library set

The authoritative dependency register is the [library master list](../library_master_list.md).

**Recommended for Phase 3**

- duckdb for filtering persisted Parquet records;
- plotly for interactive retrieval, geometry, and latency figures;
- streamlit for the evidence and failure browser;
- jinja2 for generated static HTML reports.

**Standard-library option**

- sqlite3 may store annotation workflow state without introducing a database server.

The browser is a read and annotation surface over persisted research artifacts. Metric implementations, taxonomy aggregation, and canonical result generation must remain outside Streamlit.

LangChain and generator-provider libraries remain deferred until Phase 4.

## 11. Required Outputs

1. Versioned taxonomy specification.
2. Annotation handbook with positive, negative, and boundary examples.
3. Pilot annotation report.
4. Frozen audit sample manifest.
5. Raw and adjudicated annotation records.
6. Inter-annotator reliability report.
7. Category confusion analysis.
8. Failure-frequency estimates with sampling caveats.
9. Quantitative-to-qualitative correlation analysis.
10. Evidence browser specification and validated browser.
11. Phase 3 failure atlas report.

### 11.1 Scaled index-evaluation contract

The canonical scaled evaluation uses the frozen 5,000-image index suite and one
versioned caption manifest containing nested query sets:

\[
Q_{50} \subset Q_{100} \subset Q_{1000}.
\]

Each query is one COCO caption attached to a distinct indexed image. The same
caption embeddings and the same query order are used for Flat, IVF-Flat, PQ,
OPQ, and IVF-PQ. Saved indexes are loaded rather than rebuilt during retrieval
evaluation.

The comparison table contains one row per index type and reports:

- exact top-1 agreement and exact-neighbour recovery@5 against Flat;
- source-image Top-1 Accuracy and source-image Hit@5;
- semantic Precision@5 and highly-relevant Precision@5;
- semantic Hit@5 and nDCG@5;
- mean and p95 query latency;
- index build time, storage, bytes per vector, and compression versus Flat;
- 95% bootstrap confidence intervals for every query-dependent metric,
  including mean and p95 latency.

Bootstrap intervals resample complete query records with replacement so each
resampled record retains its ranking, relevance judgments, and latency. Index
type, serialized index size, bytes per vector, compression, and build time are
fixed properties of the saved artifact and therefore do not receive query-level
confidence intervals.

## 12. Validity and Ethics Risks

| Risk | Mitigation |
|---|---|
| Taxonomy reflects one person's intuitions | Pilot with multiple annotators and explicit boundary rules |
| Categories overlap excessively | Separate primary cause from contributing labels |
| Browser encourages cherry-picking | Preserve sampling provenance and population context |
| Model identity biases judgment | Blind identity where feasible |
| Sensitive image content appears | Respect dataset terms and define safe display policy |
| Annotator fatigue reduces quality | Limit batch size and monitor disagreement drift |
| Rare categories appear reliable | Report support counts and uncertainty |
| Adjudication erases disagreement | Preserve raw labels and rationale |

## 13. Jira-Style Epic

**Epic key:** MMRA-3  
**Epic name:** Build an auditable taxonomy and browser for multimodal retrieval failures

### User story

**As a** researcher diagnosing retrieval behavior,  
**I want** a reliable taxonomy and evidence browser linked to exact experiment records,  
**so that** qualitative conclusions are reproducible, reviewable, and connected to quantitative outcomes.

### Dependencies

- Phase 1 per-query rankings and perturbation records;
- Phase 2 exact-versus-ANN comparisons;
- stable asset identifiers;
- enough reviewed cases for pilot and reliability analysis;
- at least two annotators for the reliability subset.

## 14. Acceptance Criteria

### AC1  -  Operational definitions

Every taxonomy category has inclusion rules, exclusion rules, and at least one boundary example.

### AC2  -  Primary and contributing causes

The annotation format distinguishes one primary diagnosis from optional contributing labels.

### AC3  -  Uncertainty support

Annotators can select unknown, ambiguous, annotation-error, and insufficient-evidence outcomes.

### AC4  -  Pilot completion

A pilot batch is independently labeled, disagreements are reviewed, and taxonomy changes are recorded before the main batch.

### AC5  -  Reliability reporting

Agreement is reported at leaf-category and parent-family levels with support counts and an appropriate chance-corrected statistic.

### AC6  -  Adjudication provenance

Raw labels, adjudicated labels, rationales, annotators, and taxonomy versions remain recoverable.

### AC7  -  Stratified sampling

The audit set includes the required success, failure, perturbation, compositional, hubness, and ANN strata.

### AC8  -  Evidence completeness

Every browser case exposes enough provenance to recover the source run and ranked results.

### AC9  -  Browser consistency

Metrics and labels displayed in the browser match persisted analysis artifacts and are not independently redefined.

### AC10  -  Filter and export

Users can filter by core strata and export stable case identifiers for external review.

### AC11  -  No cherry-pick claims

Any prevalence claim accounts for the sample design; oversampled categories are not presented as population frequencies.

### AC12  -  Scope compliance

The browser remains an analysis instrument and does not introduce generation, agents, or unrelated product features.

### AC13  -  Image-query inspection

A user can upload an image, retrieve configurable top-k results from selected saved indexes, and obtain cached pairwise multimodal judgments without changing canonical benchmark metrics.

## 15. Work Breakdown

| Story key | Story | Output |
|---|---|---|
| MMRA-301 | Draft taxonomy v0 | Initial category specification |
| MMRA-302 | Write annotation handbook | Labeling guide |
| MMRA-303 | Define stratified audit sample | Sampling specification |
| MMRA-304 | Run pilot annotation | Pilot labels |
| MMRA-305 | Revise and freeze taxonomy v1 | Change record |
| MMRA-306 | Run reliability annotation | Independent labels |
| MMRA-307 | Adjudicate disagreements | Adjudicated corpus |
| MMRA-308 | Analyze reliability and confusion | Reliability report |
| MMRA-309 | Specify evidence browser | Browser requirements |
| MMRA-310 | Validate browser provenance | Audit report |
| MMRA-311 | Correlate labels with metrics | Mixed-method analysis |
| MMRA-312 | Write failure atlas | Phase 3 report |

## 16. Definition of Ready

- Phases 1 and 2 provide stable per-query records.
- Stable identifiers join queries, corpus assets, rankings, and perturbations.
- Initial taxonomy and sampling design have been reviewed.
- Annotator availability and display policy are confirmed.
- Browser data contract is defined independently of UI technology.

## 17. Definition of Done

- all acceptance criteria pass;
- taxonomy v1 is frozen and versioned;
- pilot and main annotations are complete;
- raw disagreement is preserved;
- reliability is reported with category support;
- sampled cases remain linked to their source populations;
- browser values match persisted records;
- failure prevalence claims respect sample weights and limitations;
- the Phase 3 report connects quantitative predictors to human diagnoses;
- Phase 4 can select retrieval conditions using stable, human-interpretable failure labels.

## 18. Phase Exit Decision

Proceed to Phase 4 only when retrieval evidence can be selected by provenance and failure type, and when ambiguity, annotation error, representation failure, and ANN failure are distinguishable in the analysis corpus.
