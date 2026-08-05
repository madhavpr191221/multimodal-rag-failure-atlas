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

### 2.1 Frozen index-generation configuration

The canonical configuration is `configs/indexes/coco_clip_5000_v1.json`.

| Field | Frozen value |
|---|---:|
| Configuration ID | `coco-clip-5000-index-suite-v1` |
| Training vectors | 5,000 |
| Indexed vectors | 5,000 |
| Embedding model | `openai/clip-vit-base-patch32` |
| Embedding dimension | 512 |
| Sampling seed | 17 |
| Index families | Flat, IVF-Flat, PQ, OPQ, IVF-PQ |
| IVF `nlist` | 128 |
| IVF `nprobe` | 32 |
| PQ `m` | 32 |
| PQ `nbits` | 6 |
| PQ centroids per subquantizer | 64 |
| PQ theoretical code size | 24 bytes/vector |
| OPQ output dimension | 512 |
| Backend preference | automatic, with actual backend recorded |

The canonical `index-benchmark` command must load this file and reject a corpus size, model, embedding dimension, or seed that does not match it. Flexible `index` and `index-suite` commands remain available for explicitly named ablations.

The v1 file must not be silently edited after benchmark results are published. Any scientific parameter change requires a new configuration ID and file, such as `coco_clip_5000_v2.json`. Query count, retrieval `top_k`, VLM model, and judge concurrency are evaluation settings and are not part of index generation.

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

The index is the experimental variable. The image corpus, CLIP embeddings, query set, query vectors, `top_k`, and evaluation code must remain fixed across index families.

### 6.1 Primary retrieval-accuracy metric

Use exact Flat search as the computational reference. For query `q`, let `F_k(q)` be the Flat top-k image identifiers and `A_k(q, I)` be the top-k identifiers returned by index `I`.

\[
\operatorname{ANNRecall@k}(I)
=
\frac{1}{|Q|}
\sum_{q \in Q}
\frac{|A_k(q,I) \cap F_k(q)|}{k}
\]

Report:

- ANN Recall@k against Flat;
- ANN Recall@1, shown as top-result agreement with Flat;
- the configured value of `k` in every artifact and table heading.

This metric measures neighbour loss caused by approximate routing, quantization, and compressed-distance ranking. Flat must score `1.0` by definition.

### 6.2 Semantic quality metrics

The multimodal judge is a secondary semantic check, not the definition of index accuracy. Because the complete set of semantically relevant corpus images is unknown, do not call these measurements semantic recall.

Report:

- semantic Precision@k: fraction of judged top-k images graded `semantically close` or `highly relevant`;
- highly-relevant Precision@k: fraction of judged top-k images graded `highly relevant`;
- semantic Hit@k: fraction of queries with at least one relevant image in the top-k;
- semantic nDCG@k: graded ranking quality using grades 0, 1, and 2;
- judge grade counts and judge coverage.

### 6.3 Systems and compression metrics

For every index report:

- index size in MiB;
- bytes per indexed vector;
- compression ratio relative to Flat;
- index build or training time;
- mean query latency;
- p95 query latency;
- queries per second derived from mean latency;
- reconstruction error for compressed indexes when available;
- candidate recall before exact reranking and recall after reranking when reranking is enabled.

### 6.4 Required comparison table

The first report artifact must compare each index on one row using:

| Index | ANN Recall@k | ANN Recall@1 | Semantic Precision@k | Highly Relevant Precision@k | Semantic Hit@k | nDCG@k | Mean Latency | P95 Latency | Build Time | Size | Bytes/Vector | Compression |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|

The benchmark's central result is the retrieval-accuracy, latency, and memory frontier. Qualitative examples and VLM reasons explain the numbers but do not replace them.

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
