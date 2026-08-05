# Phase 2 - Approximate Retrieval Systems Study

## 1. Goal

Build and compare retrieval indexes from the same image corpus and the same embeddings.

The pipeline is intentionally simple:

1. images in
2. embeddings computed once
3. index variants built from those embeddings
4. caption query in
5. top-k images retrieved
6. each retrieved image judged after retrieval
7. report written

Do not add reranking, generation, a distributed vector database, or extra agent layers in this phase.

## 2. What We Are Comparing

Use the same corpus, the same query set, and the same evaluation code across these index families:

- `flat`
- `ivf-flat`
- `pq`
- `opq`
- `ivf-pq`

The point is to compare quality, memory, and speed under one consistent pipeline.

## 3. Inputs

- image corpus
- saved image embeddings
- `queries.json`
- index configuration
- optional GPU availability

## 4. Outputs

Each run should produce:

- a saved index bundle
- the retrieval results for each query
- the judge labels for each retrieved image
- a small report with metrics and examples

## 5. Required Bundle Contents

Every saved index should include:

- `index.faiss`
- `manifest.json`
- `items.parquet`
- `embeddings.npy`
- `metrics.json`

The bundle must also record:

- dataset name and split
- sample size
- image ids and file names
- embedding model and dimension
- index family
- backend (`cpu` or `gpu`)
- build seed
- top-k
- timing and memory numbers

## 6. What We Measure

Keep the measurements practical:

- top-k overlap against exact search where relevant
- judge grade counts
- semantic Recall@k
- semantic nDCG@k
- index size
- build time
- query latency
- memory use
- reconstruction error for compressed indexes

## 7. Judge Rule

Judge after retrieval, not before.

The judge sees:

- the query caption
- the retrieved image

The judge returns:

- `highly relevant`
- `semantically close`
- `irrelevant`

Optional short reasons are useful, but the judge should stay simple.

## 8. Non-Goals

This phase does not require:

- a vector database
- learned reranking
- text generation
- a web service for serving retrieval
- distributed indexing

## 9. Acceptance Criteria

- the same corpus can build each index family
- each index bundle is saved with manifest and metadata
- a caption query returns top-k images from each index
- each retrieved image can be judged after retrieval
- the report compares the index families cleanly
- the run is reproducible from saved files

## 10. Definition of Done

- index bundles exist for the selected corpus
- retrieval works from each bundle
- the judge path is wired after retrieval
- metrics are saved
- the report is readable
- there is no extra machinery beyond what the pipeline needs
