# Multimodal Retrieval Failure Atlas

A small research system for measuring how approximate vector indexes affect image retrieval quality.

The experiment uses 5,000 COCO `val2017` images and normalized CLIP embeddings. The same caption queries are sent to five FAISS indexes:

`Flat` · `IVF-Flat` · `PQ` · `OPQ` · `IVF-PQ`

For each index, the project measures semantic retrieval quality with a multimodal LLM judge, plus latency, index size, bytes per vector, and compression. A local web UI supports both caption queries and uploaded-image queries, showing the five results side-by-side.

## Current result

Q100 uses 100 fixed captions and Top-5 retrieval. “Relevant” means the VLM marked an image either highly relevant or semantically close.

| Index | Mean relevant images / 5 | Mean nDCG@5 | Compression vs Flat |
|---|---:|---:|---:|
| Flat | 89.8% | 0.929 | 1.0× |
| IVF-Flat | 90.0% | 0.928 | 1.0× |
| OPQ | 87.4% | 0.890 | 7.9× |
| IVF-PQ | 85.4% | 0.863 | 18.5× |
| PQ | 81.2% | 0.867 | 40.8× |

The full [Q100 HTML report](outputs/phase3/scaled-retrieval-evaluation/q100/report.html) includes latency, storage, confidence intervals, and index-fidelity measurements. The VLM scores semantic relevance; they are not human ground-truth labels.

## Quickstart

### 1. Install

This project uses `uv`.

```powershell
uv sync --extra cu130
```

For a CPU-only setup:

```powershell
uv sync --extra cpu
```

### 2. Add the data

Place the COCO files at:

```text
data/coco/images/val2017/
data/coco/annotations/captions_val2017.json
```

The dataset and generated FAISS indexes are intentionally not stored in Git.

### 3. Configure optional services

Copy `.env.example` to `.env` and add your tokens. `HF_ACCESS_TOKEN` helps download the CLIP model. `OPENAI_API_KEY` enables VLM judgments; retrieval still works without it.

### 4. Build the indexes

```powershell
uv run --extra cu130 mmra build-indexes
uv run --extra cu130 mmra build-query-manifest
```

### 5. Open the comparison UI

```powershell
uv run --extra cu130 mmra compare-web
```

Enter a caption or switch to Image mode and upload a JPEG, PNG, or WebP. The UI retrieves Top-K images from every index, displays each index as a separate row, and then judges the unique retrieved images.

### 6. Reproduce the benchmark

```powershell
uv run --extra cu130 mmra scaled-evaluate --query-set q100 --judge-concurrency 10
```

The VLM evaluation costs API credits and can take several minutes. Results are cached locally under `outputs/`.

## Repository layout

```text
configs/                         Frozen index configuration
data/benchmarks/                 Fixed query manifests
docs/                            Methodology and research notes
src/multimodal_rag_failure_atlas/
  comparison_web.py              Five-index web comparison service
  comparison_static/             HTML, CSS, and JavaScript UI
  indexing/                       FAISS bundle creation and search
  scaled_evaluation.py            Reproducible quality evaluation
  failure_decomposition.py        Analysis of lost Flat neighbours
tests/                            Focused unit and API tests
```

## Scope

This is currently a multimodal retrieval evaluation project, not a production chatbot. The main question is:

> How much retrieval quality do we lose when we trade exact search for speed or compression?

The next extension is retrieval-conditioned generation, followed by video retrieval.

## License

MIT. See [LICENSE](LICENSE).
