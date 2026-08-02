# Phase 2 — Approximate Retrieval Systems Study

## 1. Phase Summary

**Phase identifier:** MMRA-P2  
**Working title:** Accuracy, Latency, and Memory Trade-offs in Multimodal ANN Retrieval  
**Status:** Blocked on Phase 1 exit gate  
**Primary concern:** Retrieval-system failure  
**Semantic oracle:** Phase 1 exact cosine search  
**Phase gate:** ANN behavior is characterized across scale and difficult-query strata

Phase 2 introduces approximate nearest-neighbor retrieval only after semantic retrieval has been validated. Its purpose is to measure which errors are created by the search system rather than the embedding representation.

## 2. Research Objective

Construct and analyze a controlled accuracy-latency-memory frontier for multimodal vector retrieval. Determine whether ANN failures are uniformly distributed or concentrated among semantically difficult queries, low-margin neighborhoods, hubs, and corpus-scale regimes.

## 3. Primary Research Question

> Under what corpus, index, and query conditions does approximate search fail to reproduce exact multimodal retrieval, and how should quality, latency, and memory be traded off?

## 4. Secondary Research Questions

1. How does top-k index recall change with corpus size?
2. Which HNSW construction and search parameters dominate the trade-off?
3. Do low-margin queries suffer disproportionately from approximation?
4. Are hubs easier or harder for ANN search to reproduce?
5. Does embedding dimensionality alter memory and recall predictably?
6. How different are mean, median, p95, and p99 latency conclusions?
7. Does warm-cache performance conceal cold-start behavior?
8. How stable are results across repeated builds and insertion orders?
9. How much semantic Recall@k is lost for a given index-recall reduction?
10. Can a query-difficulty signal support adaptive search effort?

## 5. Preregistered Hypotheses

- **H1:** ANN misses will be concentrated among low-margin queries.
- **H2:** Increasing search effort will improve index recall monotonically but with diminishing latency returns.
- **H3:** Aggregate index recall will conceal worse performance in the hardest Phase 1 strata.
- **H4:** Tail latency will determine practical operating points more strongly than mean latency.
- **H5:** Build seed or insertion order will produce measurable variation near the quality frontier.
- **H6:** A simple adaptive search policy based on query difficulty can improve the quality-latency frontier.

## 6. Scope

### In scope

- exact inner-product search over normalized embeddings;
- HNSW as the primary ANN family;
- optional second ANN family only if it answers a distinct systems question;
- multiple corpus scales;
- build time, index size, memory, throughput, and latency;
- exact-to-approximate top-k overlap;
- semantic metrics inherited from Phase 1;
- repeated builds and query-order controls;
- CPU-first benchmarking with optional GPU exact-search oracle.

### Out of scope

- vector database product comparisons;
- distributed serving;
- online updates unless selected as a separate experiment;
- metadata filtering;
- learned reranking;
- generation;
- production service-level agreements.

### 6.1 Planned library set

The authoritative dependency register is the [library master list](../library_master_list.md).

**Required for Phase 2**

- faiss-cpu for exact inner-product and HNSW search;
- numpy for normalized vector interchange;
- psutil for process memory and resource measurements.

**Recommended**

- pyperf for controlled latency measurements;
- pandas and pyarrow, inherited from Phase 1, for benchmark records.

**Optional**

- hnswlib as an independent HNSW cross-check;
- duckdb for analysis of large Parquet result collections.

FAISS must be used directly for the canonical systems experiments. LangChain vector stores and managed vector databases are excluded because they hide index construction, normalization, search parameters, and timing boundaries.

## 7. Experimental Design

### Corpus scale ladder

Define at least three corpus sizes:

- **small:** validates correctness and exact-search parity;
- **medium:** exposes meaningful latency differences;
- **large:** stresses memory and ANN behavior within available hardware.

Scale should come from a documented corpus construction policy. If synthetic duplication or distractor expansion is used, its effect on density and relevance must be analyzed.

### Exact-search oracle

Database and query vectors must be normalized consistently. Exact search produces the reference top-k for each query and configuration. Index recall is defined against this oracle, while semantic recall remains defined against relevance judgments.

### HNSW factors

- graph connectivity;
- construction search effort;
- query-time search effort;
- insertion order;
- build seed where supported;
- thread count;
- query batch size;
- k;
- embedding dimensionality or controlled projection;
- corpus size.

### Measurement environments

Record CPU, memory, operating system, library version, thread settings, power mode, and process affinity policy. Separate index build measurements from query measurements.

## 8. Experiment Matrix

### P2-E1 — Exact-search reference

Measure exact-search latency, throughput, and memory at each corpus size. Validate that normalization and score ordering match Phase 1.

### P2-E2 — HNSW parameter sweep

Sweep construction and query effort over a bounded grid. Produce index-recall versus latency curves and identify dominated configurations.

### P2-E3 — Scale sensitivity

Repeat selected configurations across corpus sizes. Analyze whether fixed parameters preserve quality and tail latency.

### P2-E4 — Difficult-query stratification

Report index recall by Phase 1 margin, perturbation family, hub exposure, and semantic difficulty.

### P2-E5 — Build stability

Repeat index construction with controlled insertion orders and seeds. Quantify rank and metric variance.

### P2-E6 — Dimensionality and memory

If projection is scientifically justified, compare dimensions using the same query and corpus identities. Measure semantic degradation separately from ANN degradation.

### P2-E7 — Adaptive search exploration

Use a predeclared query-difficulty signal to select search effort. Compare against fixed-effort policies at matched latency or quality.

## 9. Metrics

### Retrieval quality

- top-k index recall against exact search;
- exact-to-ANN top-k overlap;
- first-rank disagreement;
- score and rank displacement;
- semantic Recall@k difference;
- worst-group index recall.

### Systems performance

- build time;
- serialized index size;
- resident memory and peak memory;
- queries per second;
- median, p95, and p99 latency;
- cold and warm query latency;
- throughput at declared thread counts.

### Frontier analysis

- Pareto-efficient configurations;
- area under a declared recall-latency region;
- quality at fixed latency budgets;
- latency at fixed index-recall targets;
- variance across repeated builds.

## 10. Required Outputs

1. Corpus-scale construction record.
2. Exact-search systems baseline.
3. Complete ANN configuration registry.
4. Recall-latency-memory frontier plots.
5. Tail-latency tables.
6. Query-difficulty stratified results.
7. Build-stability analysis.
8. Dominated-configuration analysis.
9. Recommended operating points for at least two hypothetical constraints.
10. Phase 2 systems report.

## 11. Validity Threats

| Threat | Mitigation |
|---|---|
| Benchmarking a warm cache only | Report cold and warm conditions separately |
| Hidden thread oversubscription | Record and control all thread settings |
| Comparing unequal preprocessing | Reuse identical persisted embeddings |
| Treating index recall as semantic quality | Report both metrics separately |
| Synthetic scale changes density | Document expansion and compare density statistics |
| Single index build | Repeat builds and insertion orders |
| Mean latency hides stalls | Report percentile distributions |
| Hardware-specific conclusions | Separate algorithmic findings from machine-specific measurements |

## 12. Jira-Style Epic

**Epic key:** MMRA-2  
**Epic name:** Characterize multimodal ANN retrieval under quality, latency, and memory constraints

### User story

**As a** retrieval systems engineer,  
**I want** exact-to-approximate benchmark results across corpus scales and query difficulty,  
**so that** I can choose an index configuration without confusing ANN approximation error with representation failure.

### Dependencies

- Phase 1 exact-search oracle;
- persisted normalized embeddings;
- Phase 1 difficult-query strata;
- approved scale-construction policy;
- stable benchmark hardware and measurement protocol.

## 13. Acceptance Criteria

### AC1 — Oracle parity

The Phase 2 exact-search implementation reproduces Phase 1 rankings and scores within declared tolerance.

### AC2 — Configuration traceability

Every ANN result identifies corpus version, index family, all build and search parameters, insertion order, seed, thread policy, and hardware.

### AC3 — Index recall

Every ANN configuration reports top-k overlap against exact search at the same k and corpus.

### AC4 — Semantic impact

Every selected operating point reports both index recall and downstream semantic Recall@k.

### AC5 — Tail latency

Median, p95, and p99 latency are reported from a declared warm-up and sampling protocol.

### AC6 — Memory accounting

Serialized size, resident memory, and peak build memory are reported or explicitly marked unavailable with justification.

### AC7 — Scale coverage

At least three corpus scales are benchmarked, or a documented resource constraint explains a reduced design.

### AC8 — Stability

Frontier configurations are rebuilt repeatedly so variation from construction randomness or insertion order is quantified.

### AC9 — Difficult-query analysis

ANN error is reported by at least similarity margin, Phase 1 failure family, and hub exposure.

### AC10 — Fair comparison

Configurations use identical embeddings, query sets, k, hardware policy, and timing methodology.

### AC11 — Operating-point recommendation

At least two recommendations are justified, such as quality-prioritized and latency-prioritized settings.

### AC12 — Scope compliance

The phase does not require a vector database, distributed service, reranker, or generator.

## 14. Work Breakdown

| Story key | Story | Output |
|---|---|---|
| MMRA-201 | Freeze scale and hardware protocol | Benchmark specification |
| MMRA-202 | Validate exact-search oracle | Parity report |
| MMRA-203 | Define ANN configuration schema | Configuration registry |
| MMRA-204 | Benchmark HNSW construction | Build results |
| MMRA-205 | Benchmark HNSW query effort | Search results |
| MMRA-206 | Run scale ladder | Scale analysis |
| MMRA-207 | Analyze difficult-query errors | Stratified results |
| MMRA-208 | Analyze build stability | Variance report |
| MMRA-209 | Explore adaptive search | Exploratory policy comparison |
| MMRA-210 | Select operating points | Decision record |
| MMRA-211 | Write Phase 2 report | Systems report |

## 15. Definition of Ready

- Phase 1 exit gate has passed.
- Exact embeddings and rankings are immutable.
- Corpus scaling policy is approved.
- Hardware and timing protocol are frozen.
- Primary index family and parameter bounds are specified.
- Resource ceilings are known.
- Primary frontier metrics are declared.

## 16. Definition of Done

- all acceptance criteria pass;
- exact-search parity is demonstrated;
- no selected configuration is dominated on all declared objectives;
- tail latency and memory accompany recall claims;
- repeated-build uncertainty is reported;
- difficult-query ANN failures are characterized;
- recommended operating points are traceable to explicit constraints;
- the systems report distinguishes machine-specific observations from general findings;
- Phase 3 can consume exact and approximate rankings with complete provenance.

## 17. Phase Exit Decision

Proceed to Phase 3 when exact and ANN failures can be automatically separated, configuration provenance is complete, and the selected operating points are defensible under declared quality and resource budgets.

## 18. Planning Reference

- [Faiss metric guidance](https://github.com/facebookresearch/faiss/wiki/MetricType-and-distances)
- [Faiss HNSW benchmark examples](https://github.com/facebookresearch/faiss/wiki/Indexing-1M-vectors)
