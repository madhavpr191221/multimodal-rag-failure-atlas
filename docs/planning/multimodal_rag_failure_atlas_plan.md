# Multimodal RAG Failure Atlas

## Project Thesis

A multimodal RAG system can fail at three separate boundaries:

1. **Representation failure** — the embedding model places relevant visual evidence far from the query.
2. **Retrieval-system failure** — approximate search misses evidence that exact search would find.
3. **Grounding failure** — the generator receives useful evidence but ignores, misreads, or overextends it.

The project's purpose is to experimentally separate these causes.

## Detailed Phase Documents

| Phase | Research focus | Detailed plan |
|---|---|---|
| Phase 1 | Exact-search image retrieval and representation failures | [Image retrieval failure study](phase1/image_retrieval_study.md) |
| Phase 2 | ANN accuracy, latency, memory, and stability | [Approximate retrieval systems](phase2/approximate_retrieval_systems.md) |
| Phase 3 | Failure taxonomy, annotation reliability, and evidence browser | [Failure taxonomy and browser](phase3/failure_taxonomy_and_browser.md) |
| Phase 4 | Causal effects of retrieved evidence on generation | [Retrieval-conditioned generation](phase4/retrieval_conditioned_generation.md) |
| Phase 5 | Video retrieval and temporal failure modes | [Video retrieval extension](phase5/video_retrieval_extension.md) |

Cross-phase dependency decisions, package roles, installation sequence, exclusions, and reproducibility requirements are maintained in the [library master list](library_master_list.md).

## Phase Dependency Chain

1. Phase 1 establishes semantic relevance, exact-search rankings, and representation failures.
2. Phase 2 treats Phase 1 exact search as the oracle and isolates ANN approximation errors.
3. Phase 3 combines semantic and ANN evidence into a reliable human-interpretable taxonomy.
4. Phase 4 uses those labeled retrieval conditions as controlled interventions on generation.
5. Phase 5 extends the same evaluation and causal framework to time-distributed visual evidence.

No phase should begin merely because the previous phase produced code. Progression requires the previous phase's acceptance criteria and definition of done to pass.

## Planning Governance

Each detailed phase document contains:

- research objectives and questions;
- preregistered hypotheses;
- scope and exclusions;
- benchmark or data policy;
- experiment matrix;
- metrics and statistical requirements;
- required outputs;
- validity threats and mitigations;
- Jira-style epic and user story;
- acceptance criteria;
- work breakdown;
- definition of ready;
- definition of done;
- phase exit decision.

Project structure, implementation technologies, and package boundaries remain intentionally undecided until the Phase 1 definition of ready is satisfied.

## Phase 1: Image Retrieval

Start without generation.

Study text-to-image and image-to-image retrieval using a frozen multimodal encoder and a controlled image-caption dataset.

### Research Questions

- When do visually similar images differ semantically?
- How sensitive is retrieval to crop, blur, occlusion, lighting, and compression?
- Does retrieval understand counts, attributes, negation, and spatial relations?
- When do generic images become embedding-space hubs?
- Which score or geometry statistics predict failure?

### Candidate Benchmark Composition

- A standard image-caption test set for conventional retrieval.
- A compositional subset emphasizing attributes, relations, and counts.
- A curated failure set containing near-duplicates and hard distractors.
- Deterministically perturbed versions of the same queries.

### Metrics

- Recall@1/5/10
- MRR and median rank
- mAP or nDCG where relevance is graded
- Clean-to-perturbed performance delta
- Neighborhood overlap
- Similarity margin between relevant and strongest irrelevant results
- Hubness and effective embedding rank

The deliverable is a report explaining which visual and semantic transformations break retrieval and why.

## Phase 2: Retrieval Systems

Compare exact cosine search with HNSW or another approximate nearest-neighbor method.

The important distinction is:

- **Semantic recall:** Did the system retrieve genuinely relevant evidence?
- **Index recall:** Did approximate search reproduce the exact-search results?

Experiments vary corpus size, HNSW parameters, embedding dimensionality, and query difficulty. The final result is a recall-latency-memory frontier stratified by easy and difficult queries.

This gives the project genuine systems content instead of merely calling a vector database.

## Phase 3: Failure Taxonomy

Create a manually inspected taxonomy:

- lexical or semantic ambiguity
- attribute confusion
- relational confusion
- counting failure
- near-duplicate confusion
- perceptual corruption
- domain shift
- dataset or annotation error
- embedding hubness
- approximate-search error

Each failure case should show the query, expected evidence, retrieved neighbors, similarities, perturbation metadata, and exact-versus-approximate disagreement.

The central portfolio artifact becomes an interactive **failure browser**, supported by quantitative experiments rather than serving as the project by itself.

## Phase 4: Retrieval-Conditioned Generation

Only now does the system become RAG.

Hold the question and vision-language generator fixed while intervening on retrieved evidence:

1. Oracle evidence
2. Naturally retrieved evidence
3. Relevant evidence mixed with distractors
4. Semantically plausible near-misses
5. Contradictory or adversarial evidence
6. No evidence

### Generation Metrics

- answer correctness
- unsupported claims
- evidence attribution
- abstention
- sensitivity to evidence order
- generator performance conditional on retrieval success

This directly investigates:

> How much multimodal hallucination is caused by retrieval, and how much remains when retrieval is perfect?

## Phase 5: Video Extension

Extend the same experimental framework to video retrieval.

### New Failure Variables

- frame-sampling strategy
- temporal-window length
- event ordering
- motion ambiguity
- shot boundaries
- camera motion
- object-identity changes
- visually similar frames with different temporal context

Compare single-frame retrieval, pooled frame embeddings, and temporally aware clip embeddings. This extension should reuse the image evaluation machinery rather than becoming a second disconnected project.

## Final Portfolio Package

The finished project should contain:

- a concise research question and preregistered hypotheses
- reproducible experiment manifests
- exact and approximate retrieval benchmarks
- perturbation and geometry studies
- a defensible failure taxonomy
- a retrieval failure browser
- an image-focused technical report
- one video extension
- one controlled retrieval-to-generation study
- documented negative results and limitations

## Proposed Resume Description

> Built a multimodal retrieval research platform that separates representation, approximate-search, and generator-grounding failures; evaluated robustness under perceptual, compositional, adversarial, and temporal distribution shifts.

## Scope Principle

The project begins as a retrieval study and earns the additional complexity of generation and video through completed experiments. Agent orchestration, generic document ingestion, and production application features are outside the initial research scope.
