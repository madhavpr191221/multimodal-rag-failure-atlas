# Phase 1 Data and Experiment Contracts

## 1. Purpose

This document defines the information that Phase 1 components exchange. It is a design contract, not an implementation. The goal is to make invalid states visible before model inference or full-dataset experiments begin.

The contracts separate four concerns:

1. **Source facts:** What the benchmark says about images, captions, and relevance.
2. **Derived representations:** What a specific model produced from those source facts.
3. **Experimental evidence:** Rankings, metrics, perturbation effects, and audits.
4. **Provenance:** Which code, data, model, environment, and configuration produced the evidence.

## 2. Contract Principles

- Records are immutable once emitted.
- IDs are stable, opaque strings; code must not infer meaning from their formatting.
- Source IDs are preserved separately from project-level IDs.
- Dataset parsing never performs model inference.
- Model encoding never decides relevance.
- Ranking never parses raw benchmark annotations.
- Aggregate metrics are always reconstructable from per-query results.
- Exclusions are explicit records, never silent filtering.
- Paths stored in durable artifacts are repository-relative when possible.
- Schema versions are mandatory and independent of project package versions.
- Optional means a field may be absent; nullable means it is present with no value. Do not confuse them.
- All timestamps use ISO 8601 UTC.
- Content fingerprints use SHA-256 unless a future ADR changes the algorithm.

## 3. Serialization Policy

| Information | Preferred representation | Reason |
|---|---|---|
| Run configuration and provenance | YAML or JSON | Human-readable, diffable, structured |
| Canonical tabular records | Parquet | Typed columns, efficient scans, PyArrow support |
| Per-query rankings and metrics | Parquet | Large, relational, analysis-friendly |
| Small audit samples | Parquet plus optional Markdown rendering | Machine-readable source with human review |
| Embedding matrices | Open decision OD-P1-002 | Must preserve alignment, dtype, metadata, and checksums |
| Figures | PNG or SVG | Report rendering |
| Report tables | Generated Markdown or CSV | Reviewable and regenerable |

Parquet files do not carry enough experimental context by themselves. Every durable artifact is accompanied by or references a manifest.

## 4. Shared Types and Conventions

### 4.1 Identifier types

| Type | Meaning | Example form |
|---|---|---|
| `DatasetId` | Logical benchmark name and edition | `coco-2017-val` |
| `SnapshotId` | Exact audited dataset snapshot | fingerprint-derived opaque ID |
| `ImageId` | Project-stable image identity | opaque string |
| `CaptionId` | Project-stable caption identity | opaque string |
| `ExampleId` | Diagnostic benchmark example | opaque string |
| `QueryId` | Retrieval query identity | opaque string |
| `CandidateId` | Candidate corpus identity | opaque string |
| `RunId` | One experiment execution | timestamp plus opaque suffix |
| `ArtifactId` | One durable generated artifact | opaque string |

Project IDs may be deterministically derived from dataset name, source type, and source ID, but consumers treat them as opaque.

### 4.2 Fingerprint

A fingerprint contract contains:

- algorithm;
- digest;
- object role;
- byte size when the object is a file;
- canonicalization procedure when hashing structured records.

Two fingerprints are comparable only when the algorithm and canonicalization procedure match.

### 4.3 Relative path

A durable relative path:

- uses forward slashes in serialized form;
- is relative to a declared root;
- cannot contain `..` traversal;
- cannot be absolute;
- is checked for existence only by the layer that owns the declared root.

## 5. Dataset Snapshot Contract

### `DatasetSnapshot`

| Field | Type | Required | Meaning |
|---|---|---:|---|
| `schema_version` | string | yes | Snapshot contract version |
| `dataset_id` | string | yes | Logical dataset edition |
| `snapshot_id` | string | yes | Exact audited snapshot identity |
| `source_name` | string | yes | Human-readable benchmark name |
| `source_version` | string | yes | Release, split, or pinned commit |
| `root_reference` | string | yes | Logical local root, not necessarily an absolute path |
| `source_files` | list of fingerprints | yes | Inputs used to construct records |
| `record_counts` | mapping | yes | Counts by record type and status |
| `created_at_utc` | timestamp | yes | Audit creation time |
| `builder_version` | string | yes | Code/schema builder identity |
| `notes` | string | no | Declared caveats |

### Invariants

- `snapshot_id` changes if any source fingerprint or canonical record changes.
- Counts include retained, excluded, and unresolved records.
- The snapshot does not contain model-specific fields.
- COCO and SugarCrepe have separate snapshots even when they reference common images.

## 6. Canonical COCO Contracts

### `ImageRecord`

| Field | Type | Required | Meaning |
|---|---|---:|---|
| `schema_version` | string | yes | Record schema version |
| `dataset_id` | string | yes | `coco-2017-val` for this phase |
| `snapshot_id` | string | yes | Parent audited snapshot |
| `image_id` | string | yes | Project-stable ID |
| `source_image_id` | integer or string | yes | Original COCO image ID |
| `relative_path` | string | yes | Path beneath the declared image root |
| `width` | positive integer | yes | Decoded image width |
| `height` | positive integer | yes | Decoded image height |
| `file_fingerprint` | fingerprint | yes | Exact image bytes |
| `media_type` | string | yes | Validated media type |
| `status` | enum | yes | `usable` or `excluded` |
| `exclusion_id` | string | conditional | Required when excluded |

### `CaptionRecord`

| Field | Type | Required | Meaning |
|---|---|---:|---|
| `schema_version` | string | yes | Record schema version |
| `dataset_id` | string | yes | Parent dataset |
| `snapshot_id` | string | yes | Parent audited snapshot |
| `caption_id` | string | yes | Project-stable ID |
| `source_annotation_id` | integer or string | yes | Original annotation ID |
| `image_id` | string | yes | Referenced canonical image |
| `text` | string | yes | Exact source caption text |
| `text_fingerprint` | fingerprint | yes | Fingerprint of canonical UTF-8 text |
| `status` | enum | yes | `usable` or `excluded` |
| `exclusion_id` | string | conditional | Required when excluded |

### COCO invariants

- Every usable caption references exactly one usable image.
- `image_id`, `caption_id`, and source IDs are unique in their domains.
- Caption text is preserved exactly; normalized text, if needed later, is a separate derived field or artifact.
- File existence and decodability are validated before an image is usable.
- Record ordering is deterministic but never used as identity.

## 7. SugarCrepe Contract

### `SugarCrepeExample`

| Field | Type | Required | Meaning |
|---|---|---:|---|
| `schema_version` | string | yes | Record schema version |
| `dataset_id` | string | yes | SugarCrepe dataset identity |
| `snapshot_id` | string | yes | Pinned snapshot |
| `example_id` | string | yes | Stable diagnostic example ID |
| `source_example_id` | string | yes | Benchmark-native identity or deterministic surrogate |
| `category` | enum | yes | One of the seven audited categories |
| `image_reference` | string | yes | Source image reference |
| `resolved_image_id` | string | conditional | Canonical image when resolution succeeds |
| `positive_text` | string | yes | Caption intended to match the image |
| `negative_text` | string | yes | Controlled hard negative |
| `positive_fingerprint` | fingerprint | yes | Exact positive text |
| `negative_fingerprint` | fingerprint | yes | Exact negative text |
| `status` | enum | yes | `usable`, `unresolved`, or `excluded` |
| `exclusion_id` | string | conditional | Required unless usable |

### Invariants

- Positive and negative text must differ.
- Category belongs to the audited seven-category vocabulary.
- A usable example has a resolved usable image.
- Pair ordering is preserved from benchmark semantics and tested on audited examples.
- Repeated source examples are reported, not silently deduplicated.

## 8. Exclusion Contract

### `ExclusionRecord`

| Field | Type | Required | Meaning |
|---|---|---:|---|
| `exclusion_id` | string | yes | Stable exclusion identity |
| `record_type` | enum | yes | Image, caption, example, query, or candidate |
| `record_id` | string | yes | Excluded record |
| `reason_code` | enum | yes | Machine-analyzable reason |
| `message` | string | yes | Human-readable evidence |
| `detected_at_stage` | string | yes | Parser, validator, encoder, evaluator, or audit |
| `recoverable` | boolean | yes | Whether corrected input can restore the record |

Initial reason codes include missing file, unreadable media, malformed annotation, duplicate ID, broken foreign key, empty text, unresolved image reference, non-finite embedding, and invalid relevance set.

An exclusion changes the relevant denominator and therefore must appear in run summaries.

## 9. Model and Embedding Contracts

### `ModelSpec`

| Field | Type | Required | Meaning |
|---|---|---:|---|
| `provider` | string | yes | Model source ecosystem |
| `model_id` | string | yes | Requested model identifier |
| `resolved_revision` | string | yes | Immutable resolved revision |
| `processor_id` | string | yes | Processor identifier |
| `processor_revision` | string | yes | Resolved processor revision |
| `embedding_dimension` | positive integer | yes | Expected shared dimension |
| `normalization` | enum | yes | `none` or `l2` |
| `model_mode` | enum | yes | Must be `evaluation` in Phase 1 |
| `trainable_parameters` | integer | yes | Must be zero for Phase 1 execution |

### `EmbeddingArtifactManifest`

| Field | Type | Required | Meaning |
|---|---|---:|---|
| `schema_version` | string | yes | Artifact schema version |
| `artifact_id` | string | yes | Stable artifact identity |
| `run_id` | string | yes | Producing run |
| `modality` | enum | yes | `image` or `text` |
| `model_spec` | ModelSpec | yes | Exact encoder identity |
| `dataset_snapshot_id` | string | yes | Source record snapshot |
| `record_manifest_fingerprint` | fingerprint | yes | Ordered input manifest |
| `row_count` | non-negative integer | yes | Number of embeddings |
| `dimension` | positive integer | yes | Embedding width |
| `dtype` | string | yes | Stored numerical type |
| `normalized` | boolean | yes | Whether rows are unit normalized |
| `ordered_record_ids` | artifact reference | yes | Row-to-record alignment |
| `matrix_reference` | artifact reference | yes | Embedding payload |
| `artifact_fingerprints` | list | yes | Payload integrity |

### Invariants

- Row count equals the number of ordered record IDs.
- Matrix shape equals row count by dimension.
- Dimension agrees with the model specification.
- All retained values are finite.
- If normalized, each row norm is within the declared tolerance of one.
- The same record ID cannot occur twice in one artifact.
- Artifact loading validates fingerprints before use.

## 10. Retrieval Task Contract

### `RetrievalTaskSpec`

| Field | Type | Required | Meaning |
|---|---|---:|---|
| `task_id` | string | yes | Stable protocol identity |
| `direction` | enum | yes | `text_to_image` or `image_to_text` |
| `query_snapshot_id` | string | yes | Query source snapshot |
| `candidate_snapshot_id` | string | yes | Candidate corpus snapshot |
| `similarity` | enum | yes | `cosine` in Phase 1 |
| `search_mode` | enum | yes | `exact` in Phase 1 |
| `tie_break_rule` | string | yes | Deterministic secondary ordering |
| `requested_k` | list of integers | yes | Retrieval cutoffs |
| `relevance_protocol` | string | yes | Named relevance definition; Phase 1 semantic retrieval uses a multimodal judge |

### `RelevanceJudgment`

| Field | Type | Required | Meaning |
|---|---|---:|---|
| `query_id` | string | yes | Retrieval query |
| `candidate_id` | string | yes | Candidate corpus item |
| `relevance_grade` | non-negative integer | yes | Binary in baseline, extensible later |
| `source` | enum | yes | Benchmark annotation, derived relation, manual judgment, or multimodal judge output |
| `protocol_version` | string | yes | Relevance policy version |

### Invariants

- Every usable query has at least one relevant usable candidate.
- Candidate IDs are unique within a corpus.
- Relevance is defined before scores are inspected.
- Phase 1 exact search evaluates every retained candidate, and semantic relevance is judged separately from the ranking step.

## 11. Per-Query Ranking Contract

### `CandidateHit`

| Field | Type | Required | Meaning |
|---|---|---:|---|
| `candidate_id` | string | yes | Retrieved candidate |
| `rank` | positive integer | yes | One-based exact rank |
| `score` | finite float | yes | Exact cosine score |
| `relevance_grade` | non-negative integer | yes | Joined relevance judgment |

### `QueryResult`

| Field | Type | Required | Meaning |
|---|---|---:|---|
| `schema_version` | string | yes | Result schema version |
| `run_id` | string | yes | Producing run |
| `task_id` | string | yes | Retrieval protocol |
| `query_id` | string | yes | Query identity |
| `query_position` | non-negative integer | yes | Deterministic processing order |
| `candidate_count` | positive integer | yes | Exact evaluated corpus size |
| `relevant_candidate_ids` | list | yes | Complete relevant set |
| `hits` | ordered list of CandidateHit | yes | Stored top-k or complete ranking |
| `best_relevant_rank` | positive integer | yes | First relevant rank |
| `best_relevant_score` | finite float | yes | Strongest relevant score |
| `strongest_irrelevant_score` | finite float | conditional | Required when an irrelevant candidate exists |
| `relevance_margin` | finite float | conditional | Relevant score minus strongest irrelevant score |
| `exclusion_id` | string | conditional | Present only for excluded queries |

### Invariants

- Ranks begin at one and increase without duplication.
- Scores are non-increasing under the declared tie rule.
- Candidate IDs do not repeat.
- Best relevant rank and score agree with the ranked candidates.
- Aggregate metrics can be recomputed from these records and relevance data.

## 12. Aggregate Metric Contract

### `MetricResult`

| Field | Type | Required | Meaning |
|---|---|---:|---|
| `run_id` | string | yes | Producing run |
| `task_id` | string | yes | Retrieval protocol |
| `metric_name` | string | yes | Versioned metric identity |
| `metric_value` | finite float | yes | Aggregate estimate |
| `query_count` | positive integer | yes | Included queries |
| `excluded_query_count` | non-negative integer | yes | Excluded queries |
| `subgroup` | mapping | no | Category or condition selectors |
| `interval_method` | string | no | Uncertainty method |
| `confidence_level` | float | no | Requested coverage |
| `lower_bound` | finite float | no | Interval lower bound |
| `upper_bound` | finite float | no | Interval upper bound |
| `metric_protocol_version` | string | yes | Exact definition version |

Metrics with intervals must include the method, confidence level, and resampling unit. COCO caption-query intervals must state whether resampling respects image grouping.

## 13. Perturbation Contracts

### `PerturbationSpec`

| Field | Type | Required | Meaning |
|---|---|---:|---|
| `perturbation_id` | string | yes | Stable transformation identity |
| `modality` | enum | yes | Image or text |
| `family` | string | yes | Blur, occlusion, relation change, and so on |
| `semantic_intent` | enum | yes | Preserving, changing, or destructive |
| `severity_name` | string | yes | Human-readable level |
| `severity_value` | scalar or mapping | yes | Exact parameters |
| `seed_policy` | string | yes | Deterministic seed derivation |
| `implementation_version` | string | yes | Transformation version |

### `PairedPerturbationResult`

Stores query ID, clean and perturbed run IDs, perturbation ID, clean and perturbed relevant rank, score, margin, top-1 candidate, top-k overlap, embedding displacement, and first-failure indicators.

### Invariants

- Severity zero is identity and reproduces the clean input fingerprint.
- Paired records share the same underlying semantic query identity.
- Random transformations derive seeds from recorded inputs.
- Semantics-preserving versus semantics-changing intent is declared before evaluation.

## 14. Failure Audit Contract

### `FailureAuditRecord`

Required fields are audit ID, query ID, run ID, sampling stratum, expected candidates, inspected hits, taxonomy labels, evidence note, model-error status, benchmark-ambiguity status, annotator confidence, auditor identity, and audit timestamp.

Multiple labels are allowed. `model_error` and `benchmark_ambiguity` are separate fields because both may be plausible. Uncertainty must never be encoded as a confident model failure.

## 15. Run Manifest Contract

### `RunManifest`

The manifest is the root provenance object. It includes:

- schema version and run ID;
- start and completion timestamps;
- Git commit, branch, and dirty-state flag;
- invoked command and sanitized arguments;
- Python and dependency versions;
- operating system, device, CUDA, and dtype details;
- model specification;
- dataset snapshot references;
- configuration fingerprint;
- seeds and determinism settings;
- input artifact references;
- output artifact references;
- record counts and exclusions;
- run status: planned, running, completed, failed, or cancelled;
- failure details when not completed.

### Invariants

- A completed run references all output fingerprints.
- A failed run retains partial provenance and the failure reason.
- Secrets and authentication tokens are never serialized.
- Dirty state is recorded; it is not automatically prohibited during development.
- Reportable final runs should use a clean commit unless explicitly justified.

## 16. Component Boundary Contracts

These conceptual interfaces guide later Python design without prescribing implementations:

| Boundary | Input | Output | Must not do |
|---|---|---|---|
| COCO adapter | Raw COCO files | Canonical image/caption records and exclusions | Encode images or compute metrics |
| SugarCrepe adapter | Raw category files plus image resolver | Canonical examples and exclusions | Guess unresolved images |
| Dataset validator | Canonical records | Validation report and snapshot | Mutate source records |
| Encoder | Ordered usable records plus ModelSpec | Embedding artifact | Define relevance or rankings |
| Exact ranker | Query and candidate embeddings plus task spec | Query results | Parse datasets or aggregate claims |
| Evaluator | Query results and relevance | Metric results | Re-encode inputs |
| Perturbation runner | Clean records plus perturbation spec | Derived records and pair mapping | Overwrite clean records |
| Audit sampler | Per-query evidence plus sampling policy | Audit assignments | Label failures automatically as truth |
| Reporter | Machine-readable evidence | Tables, figures, narrative inputs | Become the source of metric truth |

## 17. Validation Order

1. Validate schema shape and required fields.
2. Validate scalar constraints and enums.
3. Validate uniqueness.
4. Validate foreign keys and relationships.
5. Validate fingerprints and files.
6. Validate cross-artifact alignment.
7. Validate scientific invariants.

Validation errors should name the contract, record ID, violated rule, observed value, and expected condition.

## 18. Contract Evolution

- Begin at schema version `1.0` only after fixtures validate the design.
- Additive optional fields may increment the minor version.
- Renamed fields, changed meanings, or changed invariants require a major version.
- Readers reject unsupported major versions.
- Migrations create new artifacts; they do not silently rewrite historical evidence.

## 19. First Contract Fixtures

Before full implementation, manually construct tiny fixtures containing:

- two images and three captions;
- one image with two relevant captions;
- one malformed caption foreign key;
- one excluded unreadable image;
- one SugarCrepe positive-negative pair;
- one tied retrieval ranking;
- one perturbation identity pair;
- one ambiguous failure audit.

These fixtures are small enough to calculate by hand and become the first executable specification when implementation begins.

## 20. Contract Definition of Done

- Every Phase 1 artifact maps to a named contract.
- Identity, ordering, relevance, exclusion, and provenance rules are explicit.
- Aggregate claims reconstruct from per-query evidence.
- Dataset, model, ranking, evaluation, and reporting responsibilities do not leak across boundaries.
- The tiny fixtures can express both valid and intentionally invalid states.
- Open storage choices remain labeled as open decisions rather than accidental defaults.



