# Phase 2A Storage Contract

## 1. Purpose

Phase 2A needs a reproducible storage layout for exact and approximate retrieval experiments.
This contract keeps the benchmark artifacts self-describing so that a run can be rebuilt,
compared, and audited later without guessing which corpus, vectors, or index settings were used.

This contract is for the indexing-ablation track only. It does not define the Phase 2B hard-query
benchmark output format.

## 2. Storage Principles

- One corpus snapshot should produce one immutable artifact bundle.
- The bundle must separate raw item metadata, embeddings, index binaries, and evaluation output.
- File names must be deterministic and encode the corpus, model, backend, and index family.
- Every bundle must contain enough metadata to identify the exact build inputs and search settings.
- Hybrid retrieval fields may be stored, but they must not alter the pure indexing ablation unless the experiment explicitly says so.

## 3. Artifact Root

Use a single root for all Phase 2A artifacts:

`outputs/phase2a/`

Recommended structure:

```text
outputs/phase2a/
  coco-s5000/
    clip-vit-base-patch32/
      cpu/
        coco-index-flat/
          index.faiss
          manifest.json
          items.parquet
          embeddings.npy
          metrics.json
        coco-index-ivf-flat/
          ...
        coco-index-pq/
          ...
        coco-index-opq/
          ...
        coco-index-ivf-pq/
          ...
      gpu/
        coco-index-flat/
          ...
```

The exact corpus folder name should reflect the dataset and sample size. If a future experiment
uses a different corpus or split, the same structure should still apply.

## 4. Required Files

Each index bundle must contain these files:

### 4.1 `index.faiss`

The serialized FAISS index file.

- Must be the exact index used for search.
- Must not be overwritten by a different configuration.
- Must be loadable without extra hidden state.

### 4.2 `manifest.json`

The build manifest. This is the main provenance record.

### 4.3 `items.parquet`

The per-image metadata table for the indexed corpus.

### 4.4 `embeddings.npy`

The normalized embedding matrix used to build the index.

### 4.5 `metrics.json`

The evaluation summary for the bundle.

Optional companion files are allowed, but the four files above are the minimum contract.

## 5. Manifest Schema

### 5.1 Identity fields

- `artifact_version`
- `dataset_name`
- `dataset_split`
- `sample_size`
- `image_count`
- `image_ids`
- `file_names`
- `source_manifest`
- `created_at`
- `git_commit`

### 5.2 Embedding fields

- `embedding_model`
- `embedding_dim`
- `preprocess_version`
- `normalization`
- `vector_dtype`
- `vector_count`
- `embedding_checksum`

### 5.3 Index fields

- `index_family`
- `metric`
- `backend`
- `device_ids`
- `faiss_version`
- `nlist`
- `nprobe`
- `m`
- `nbits`
- `opq_dim`
- `training_sample_size`
- `rerank_enabled`
- `rerank_model`
- `build_seed`
- `build_time_seconds`
- `index_size_bytes`
- `peak_memory_bytes`

### 5.4 Retrieval fields

- `top_k`
- `query_set_version`
- `query_count`
- `distance_metric`
- `search_time_ms`
- `query_batch_size`

### 5.5 Metadata fields reserved for hybrid retrieval

These fields may be stored for later lexical, filtered, or hybrid retrieval experiments:

- `captions`
- `caption_count`
- `tags`
- `objects`
- `attributes`
- `scene_category`
- `ocr_text`
- `source`
- `license`
- `width`
- `height`
- `aspect_ratio`
- `checksum`

## 6. Required Metadata Table Columns

`items.parquet` must include at least:

- `image_id`
- `file_name`
- `path`
- `dataset`
- `split`
- `width`
- `height`
- `aspect_ratio`
- `captions`
- `caption_count`
- `tags`
- `objects`
- `attributes`
- `scene_category`
- `ocr_text`
- `source`
- `license`
- `checksum`

Additional columns are allowed if they are documented in `manifest.json`.

## 7. Index Family Naming

Use these names for the `index_family` field and the leaf bundle name after `coco-index-`:

- `flat`
- `ivf-flat`
- `pq`
- `opq`
- `ivf-pq`

If a future experiment adds another family, document it here before using it in the runner.

## 8. GPU and CPU Rules

- A GPU build must be labeled `backend: gpu`.
- A CPU build must be labeled `backend: cpu`.
- If GPU is unavailable, the same runner must fall back to CPU without changing the artifact schema.
- GPU and CPU artifacts must never share a directory.
- `device_ids` must be explicit when GPU is used.

## 9. Evaluation Output

`metrics.json` should contain the bundle-level summary fields that matter for comparison:

- recall@k
- MRR
- nDCG
- reconstruction error
- reranking gain
- latency statistics
- memory statistics
- query difficulty breakdowns

If a metric is not measured, it should be omitted or marked as `null` explicitly.

## 10. Reproducibility Rules

- The same corpus snapshot must always produce the same `image_ids` and `file_names`.
- The same embeddings must produce the same `embedding_checksum`.
- The same index parameters must produce the same `manifest.json` fields.
- A manifest must always be written before evaluation results are recorded.
- If a bundle is rebuilt, it must either overwrite the exact same logical artifact or be written to a new versioned path.

## 11. Minimal Example

```json
{
  "artifact_version": "phase2a-v1",
  "dataset_name": "coco",
  "dataset_split": "val2017",
  "sample_size": 5000,
  "image_count": 5000,
  "embedding_model": "openai/clip-vit-base-patch32",
  "embedding_dim": 512,
  "index_family": "ivf-pq",
  "metric": "inner_product",
  "backend": "gpu",
  "device_ids": [0],
  "nlist": 4096,
  "m": 32,
  "nbits": 8,
  "opq_dim": 512,
  "build_seed": 17
}
```

## 12. Contract Exit Check

Before implementation starts, the following must be unambiguous:

- where the bundle root lives;
- which files every bundle must contain;
- which metadata fields are required;
- which fields are reserved for future hybrid retrieval;
- how CPU and GPU outputs are separated.
