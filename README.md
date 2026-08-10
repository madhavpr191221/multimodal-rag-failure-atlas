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

## Latest failure analysis

The Q1000 failure analysis looks at 1,000 fixed COCO captions. Flat search is the reference: for each caption, we compare the approximate index with Flat's top five images.

| Index | Flat neighbours recovered in top-5 | Flat neighbours found in top-50 | Recovery after exact reranking |
|---|---:|---:|---:|
| Flat | 100.0% | 100.0% | 100.0% |
| IVF-Flat | 99.0% | 99.0% | 99.0% |
| PQ | 31.0% | 83.2% | 83.2% |
| OPQ | 41.7% | 93.2% | 93.2% |
| IVF-PQ | 39.0% | 88.9% | 88.9% |

The interesting part is the gap between the first two PQ columns. PQ often finds the right images somewhere in its first 50 candidates, but its compressed distance scores put many of them below the final top five. Scoring those 50 candidates again with the original CLIP vectors brings the useful candidates back up. In other words, compression is not only losing images; it is also putting good candidates in the wrong order.

OPQ does better than ordinary PQ: it keeps more Flat neighbours in the candidate pool and has fewer severe losses. IVF-Flat is very close to Flat, so the main problem here is not IVF routing. It is the distortion introduced by product quantization.

The accompanying VLM audit contains 60 deliberately selected Flat-versus-approximate disagreements: 20 PQ, 20 OPQ, and 20 IVF-PQ cases. It is there to explain what the failures look like visually, not to replace the numerical measurements.

See the [Q1000 failure-atlas report](reports/q1000-failure-atlas/report.html) for the recovery decomposition, mechanical failure counts, reconstruction errors, and VLM case cards.

## Index-to-image generation

The web UI also includes an `Index → Image` tab. This is a small downstream experiment:

```text
caption → caption index → top-k retrieved captions → local diffusion model → VLM judgment
```

The same caption is sent through Flat, IVF-Flat, PQ, OPQ, and IVF-PQ. Each index produces a different set of retrieved captions, and those captions are added to the generation prompt. A local Stable Diffusion 1.5 model then generates one image per index. The VLM judges query fidelity, attribute fidelity, visual coherence, unsupported details, and contradictions.

This is not pixel-by-pixel comparison against a COCO image. It asks a simpler question: **does worse caption retrieval lead to a less faithful generated image?** The UI shows the generated images, scores, latency, and the exact retrieved captions used for each prompt.

Caption indexes are cached locally under `outputs/phase4/caption-indexes/`. They are trained on the first generation request and loaded from disk after that. The cache is intentionally not committed to Git.

### Q10 generation-failure pilot

The first 10-query pilot produced 50 images: one per query and index. All 50 received VLM judgments. A targeted second VLM pass examined the three weakest cases for each index. The cases were selected from low query/attribute scores or explicit contradictions, so these counts describe the selected audit set rather than the full benchmark population.

The audit found 32 mechanically flagged cases overall and labeled the 15 inspected cases as follows:

| Failure category | Audited cases |
|---|---:|
| Caption contamination | 8 |
| Retrieval-context mismatch | 4 |
| Action or relation loss | 2 |
| Count loss | 1 |

These labels mean:

| Term | Meaning |
|---|---|
| Caption contamination | An unrelated retrieved caption introduces the wrong object, scene, or detail into the generation prompt. |
| Retrieval-context mismatch | The retrieved captions broadly describe a different subject or situation from the original query. |
| Action or relation loss | The main objects are present, but the requested action or relationship is missing or wrong—for example, a dog beside a table instead of under it. |
| Count loss | The generated image contains the wrong number of requested objects. |
| Attribute loss | A requested property is missing or changed, such as black becoming brown. |
| Generation artifact | The retrieved context is reasonable, but the generated image has visual, anatomical, or compositional defects. |
| Judge ambiguity | The image or evidence is too unclear to assign a confident failure category. |

The practical pattern is clear: misleading retrieved captions can steer the generator toward the wrong object or scene. Examples include a black dog becoming a horse, two dogs becoming sheep or cattle, and a dog-under-a-table query becoming people around a table. `IVF-PQ` was the weakest downstream index in this pilot, but the audit is diagnostic rather than a final unbiased failure-rate estimate. The [generation failure report](outputs/phase4/caption-generation-q10/generation-failure-report.html) contains the case cards, retrieved captions, generated images, and VLM explanations.

### Joined retrieval-to-generation evaluation

The Phase 5 linker connects the retrieval and generation measurements instead of reporting them separately. It reuses the same ten queries and saved Q10 generated images. For each caption index, it measures exact-neighbour recovery, top-50 candidate coverage, exact reranking recovery, VLM relevance of the associated retrieved images, and the saved generation scores.

| Index | Caption recovery@5 | VLM retrieval grade (0-2) | Generation fidelity | Attributes / relations |
|---|---:|---:|---:|---:|
| Flat | 100.0% | 1.14 | 4.20 | 3.90 |
| IVF-Flat | 98.0% | 1.10 | 3.60 | 3.60 |
| PQ | 26.0% | 0.90 | 4.00 | 3.80 |
| OPQ | 66.0% | 1.12 | 4.00 | 3.60 |
| IVF-PQ | 40.0% | 0.96 | 3.40 | 3.10 |

Across the 50 query/index rows, retrieval VLM grade and generation fidelity had a descriptive Spearman correlation of `0.415`. This is an association, not proof that retrieval caused the generation score. The [formal linked report](outputs/phase5/retrieval-generation-link/report.html) contains the methodology, full table, scatter plot, and query-level evidence. The [worked example](docs/portfolio/retrieval_generation_link_explained.md) explains the pipeline with a concrete dog-and-street query.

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

Use the `Retrieval Failure Atlas` tab to inspect image retrieval failures. Use the `Index → Image` tab to compare how each index's caption context affects local image generation.

To browse the saved Q1000 failure cases, first run:

```powershell
uv run --extra cu130 mmra analyze-index-failures --query-set q1000 --vlm-cases-per-index 20
```

Then open `http://127.0.0.1:7860/failure-atlas` while `compare-web` is running. The Failure Atlas uses saved VLM judgments and does not make new API calls.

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
