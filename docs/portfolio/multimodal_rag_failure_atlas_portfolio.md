---
title: "Multimodal Retrieval Failure Atlas"
subtitle: "What approximate image indexes preserve, lose, and pass downstream"
author: "Madhav"
format:
  html:
    toc: true
    number-sections: true
    theme: cosmo
---

> **Portfolio artifact.** This is a compact technical account of the project rather than a framework tutorial. The question is simple: when an image retrieval index is compressed or approximate, what does it lose, why does it lose it, and does that loss change a downstream image-generation result?

## Executive summary

The project began as a multimodal RAG image-retrieval system and became a small **failure atlas** for retrieval. The corpus is 5,000 COCO images with associated captions. A CLIP model maps images and text into the same 512-dimensional embedding space. The same query is then sent to five FAISS index families:

1. **Flat**: exact exhaustive search; the reference system.
2. **IVF-Flat**: searches only selected coarse clusters, but keeps full vectors.
3. **PQ**: stores product-quantized codes instead of full vectors.
4. **OPQ**: rotates the embedding space before product quantization.
5. **IVF-PQ**: combines coarse routing and product quantization.

The project measures three different things instead of hiding them behind one score:

- **retrieval mechanics**: did an approximate index return the same neighbours as exact Flat search?
- **semantic usefulness**: did a multimodal judge consider the retrieved image relevant to the text query?
- **downstream effect**: when retrieved captions condition a local diffusion model, does the generated image still satisfy the original query?

The strongest result is also the clearest failure:

> PQ recovered only **31.0%** of Flat's exact top-five neighbours in the Q1000 audit, but its top-50 candidate pool contained **83.2%** of those neighbours. Exact reranking recovered that 83.2%. The main problem was therefore not always candidate omission; it was compressed-distance misordering.

This is useful engineering evidence because it separates *where* an approximate index fails from the vague statement that “recall went down.”

## The system in one picture

```mermaid
flowchart LR
    Q[Text caption or query image] --> E[CLIP encoder]
    E --> F[Flat exact index]
    E --> I[IVF-Flat]
    E --> P[PQ]
    E --> O[OPQ]
    E --> IP[IVF-PQ]
    F --> R[Top-k retrieved items]
    I --> R
    P --> R
    O --> R
    IP --> R
    R --> M[Mechanical comparison with Flat]
    R --> V[Multimodal judge]
    R --> C[Retrieved captions]
    C --> G[Local diffusion model]
    G --> J[Multimodal generation judge]
```

The first half is retrieval evaluation. The second half asks whether caption retrieval changes image generation. The generation experiment does **not** compare generated pixels with a COCO photograph; it scores whether the generated image follows the original caption.

## Data and representation

The working corpus contains 5,000 COCO image records. Each record keeps the image filename, image path, image identifier, and its source captions. The retrieval experiment uses one CLIP embedding per image for image queries and one CLIP embedding per text query for caption queries.

After L2 normalization, similarity is cosine similarity:

$$
s(q,x) = \frac{q^\top x}{\lVert q\rVert_2\lVert x\rVert_2}.
$$

For normalized vectors this is simply a dot product. The exact Flat index computes this score against every stored vector. The other indexes approximate the same ranking using routing and/or compressed representations.

## Index families

| Index | What it does | Main possible failure |
|---|---|---|
| Flat | Compares the query with every full vector | Slow at larger scale, but serves as the reference |
| IVF-Flat | Sends the query to selected coarse clusters, then compares full vectors there | A good neighbour may be in a cluster that was not searched |
| PQ | Replaces each vector with short codebook indices | Approximate distances can put the right neighbour at the wrong rank |
| OPQ | Learns a rotation before PQ to make quantization easier | Rotation helps some directions, but compression still distorts distances |
| IVF-PQ | Routes first and then searches compressed codes | Can lose candidates through routing and misorder them through quantization |

“Training” an FAISS index means learning its codebooks or coarse centroids from the embedding vectors. It is not model training in the neural-network sense. Once trained, all 5,000 vectors are added to the searchable index. The same corpus and the same index configurations are used for the comparisons.

## How retrieval quality is measured

The project uses Flat as a practical reference, not as a claim that Flat is the only definition of semantic truth.

### Exact-neighbour recovery@5

For query $q$, let $N_5^{Flat}(q)$ be the five images returned by Flat and $N_5^{A}(q)$ the five returned by an approximate index $A$:

$$
\text{Recovery@5}(q)=
\frac{|N_5^{A}(q)\cap N_5^{Flat}(q)|}{5}.
$$

This asks: **how many of Flat's five neighbours did the index recover?** It is not semantic recall over an unknown set of all relevant images. It is exact-neighbour agreement with the chosen reference.

### Flat-neighbour coverage in the top-50

The approximate index first returns 50 candidates. We then ask how many of Flat's true top-five neighbours appear anywhere in those 50:

$$
\text{Coverage@50}(q)=
\frac{|N_5^{Flat}(q)\cap N_{50}^{A}(q)|}{5}.
$$

This separates **candidate loss** from **ranking distortion**. If coverage is high but recovery@5 is low, the candidates are present but the approximate distance ranked them badly.

### Recovery after exact reranking

The top-50 approximate candidates are rescored with the original full vectors. The resulting top five are compared with Flat. A large improvement means approximate search found the material but its compressed scoring was unreliable.

### Routing gain

For an IVF index, we also search every IVF cluster. The difference between exhaustive-IVF recovery and normal routed-IVF recovery estimates how much was lost by searching only the selected clusters:

$$
\text{Routing gain}=
\text{Recovery}_{\text{exhaustive IVF}}-
\text{Recovery}_{\text{normal IVF}}.
$$

A positive value means routing skipped useful candidates. A zero means that, for this audit, searching every cluster did not improve the top-five recovery.

### Semantic judgement

For a text query, the VLM receives the query caption and each retrieved image. It returns a structured grade:

- `0`: irrelevant;
- `1`: semantically close, but misses an important part;
- `2`: highly relevant, satisfies the main request.

This is a separate experiment from exact-neighbour recovery. Two different COCO images can both be good answers to “a dog running through grass,” even if only one appears in Flat's exact top five.

### nDCG@5

nDCG rewards relevant images near the top. With graded relevance $g_r$ at rank $r$:

$$
DCG@5=\sum_{r=1}^{5}\frac{2^{g_r}-1}{\log_2(r+1)},
\qquad
nDCG@5=\frac{DCG@5}{\text{ideal }DCG@5}.
$$

It is useful when a result can be partially useful rather than simply right or wrong.

## Q1000 retrieval results

The Q1000 audit evaluates 1,000 fixed caption queries and compares each approximate result to Flat's exact result.

| Index | Exact neighbours recovered@5 | Flat neighbours found in top-50 | Recovered after exact reranking | Mean reconstruction error |
|---|---:|---:|---:|---:|
| Flat | 100.0% | 100.0% | 100.0% | — |
| IVF-Flat | 99.0% | 99.0% | 99.0% | — |
| PQ | 31.0% | 83.2% | 83.2% | 0.478 |
| OPQ | 41.7% | 93.2% | 93.2% | 0.425 |
| IVF-PQ | 39.0% | 88.9% | 88.9% | 0.411 |

![Exact recovery, candidate coverage, and exact reranking.](assets/figures/retrieval_recovery.png)

The PQ result is the important one. It does not mean that only 31% of the useful images exist in the index. It means only 31% of Flat's exact top-five images occupy the approximate index's top five. Looking deeper, 83.2% are present in the top-50 candidate pool. Exact reranking cannot recover the remaining 16.8% because those candidates were never returned, but it can recover the candidates that PQ merely misordered.

![Compression versus exact-neighbour recovery.](assets/figures/compression_recovery.png)

Compression is measured as the Flat index storage divided by the compressed index storage. The exact values behind the plot are:

| Index | Compression relative to Flat | Exact neighbours recovered@5 | Recovery not recovered |
|---|---:|---:|---:|
| Flat | 1.0x | 100.0% | 0.0% |
| IVF-Flat | 1.0x | 99.0% | 1.0% |
| PQ | 40.8x | 31.0% | 69.0% |
| OPQ | 7.9x | 41.7% | 58.3% |
| IVF-PQ | 18.5x | 39.0% | 61.0% |

The trade-off is visible: PQ is much smaller, but it gives up exact-neighbour recovery. “Recovery not recovered” is simply $100\%-\text{recovery}$; it is not a separate error model.

## Mechanical failure atlas

The failure labels below are computed by comparing an index against Flat. They are not guesses from the VLM.

| Failure | Plain-English meaning | How it is detected |
|---|---|---|
| Routing omission | The useful Flat neighbour was not in the searched IVF clusters | It appears when exhaustive IVF recovers it but normal IVF does not |
| Quantized rank displacement | The candidate exists, but compressed distance puts it in a different position | It is in the approximate candidate pool but not in the same exact top-five position/order |
| Severe quantization displacement | The compressed rank moves far enough to threaten top-five retrieval | Its approximate rank is beyond the configured displacement threshold |
| Candidate omission | The approximate candidate pool never contains the Flat neighbour | It is absent from the top-50 approximate candidates |
| Unexplained | The observed loss does not match the implemented routing or quantization checks | It is the residual category, not a claim about the cause |

The Q1000 counts show the mechanism clearly: IVF-Flat has a small routing problem, while PQ and its variants have thousands of rank-displacement events. That is why the project inspects candidate coverage and reranking rather than reporting one recall number.

## Visual retrieval examples

The images below are generated outputs from the retrieval-conditioned generation pilot. They are included as visual evidence, not as a replacement for the aggregate measurements.

### Attribute swap

**Query:** a dog jumping over a fence. The retrieved captions can preserve “dog” and “jumping” while changing the requested object or setting. This is a retrieval-context problem even when the image itself looks plausible.

| Flat | PQ | IVF-PQ |
|---|---|---|
| ![Flat attribute case](assets/gallery/attribute-swap-flat.png) | ![PQ attribute case](assets/gallery/attribute-swap-pq.png) | ![IVF-PQ attribute case](assets/gallery/attribute-swap-ivf-pq.png) |

### Count mismatch

**Query:** two dogs playing on grass. A retrieved description about one animal, several animals, or a different animal can contaminate the generation context. The judge checks the requested count rather than rewarding a generally plausible animal scene.

| Flat | PQ | IVF-PQ |
|---|---|---|
| ![Flat count case](assets/gallery/count-mismatch-flat.png) | ![PQ count case](assets/gallery/count-mismatch-pq.png) | ![IVF-PQ count case](assets/gallery/count-mismatch-ivf-pq.png) |

### Spatial relation

**Query:** a dog under a table. “Dog” and “table” alone are not enough; the relation matters. This case tests whether retrieval context preserves the spatial relationship rather than just the objects.

| Flat | PQ | IVF-PQ |
|---|---|---|
| ![Flat relation case](assets/gallery/relation-flat.png) | ![PQ relation case](assets/gallery/relation-pq.png) | ![IVF-PQ relation case](assets/gallery/relation-ivf-pq.png) |

## From retrieval to image generation

The second experiment uses the same five image indexes, but indexes **captions** associated with the corpus images. The pipeline is:

```mermaid
flowchart LR
    Q[Original caption] --> T[Text CLIP embedding]
    T --> X[Caption index]
    X --> K[Top-k similar captions]
    Q --> P[Generation prompt]
    K --> P
    P --> D[Local diffusion model]
    D --> I[Generated image]
    Q --> J[Multimodal judge]
    I --> J
    J --> S[Query fidelity, attributes, coherence]
```

The original caption remains the primary instruction. Retrieved captions are supporting context. This matters because a bad index can supply a plausible but wrong description and push the generator toward the wrong object, count, or relation.

### Generation quality is not retrieval recall

The VLM scores each generated image on three 1–5 scales:

- **query fidelity**: does the image satisfy the original caption?
- **attribute/relation fidelity**: are the requested objects, counts, properties, and relationships present?
- **visual coherence**: is the image internally understandable and visually consistent?

The judge also reports unsupported details and contradictions. The project does not compare generated pixels to a COCO image because many different images can validly satisfy the same caption.

## Q10 generation pilot

The pilot used ten fixed queries, five caption indexes, one local diffusion model, and a multimodal judge. The table reports the mean judge scores across the ten queries.

| Index | Query fidelity | Attributes / relations | Visual coherence |
|---|---:|---:|---:|
| Flat | 4.2 | 3.9 | 3.9 |
| IVF-Flat | 3.6 | 3.6 | 4.0 |
| PQ | 4.0 | 3.8 | 4.0 |
| OPQ | 4.0 | 3.6 | 3.8 |
| IVF-PQ | 3.4 | 3.1 | 3.9 |

![Mean VLM scores for the Q10 generation pilot.](assets/figures/generation_scores.png)

The pilot suggests a downstream penalty for IVF-PQ, especially on attributes and relations. It is not enough evidence to claim a universal causal law: the sample is small, generation is stochastic, and the caption-index experiment is separate from the image-index recovery audit. It is evidence that index quality can matter after retrieval, not just inside the retrieval table.

## Joined retrieval-to-generation result

To connect the two experiments, I reused the same ten Q10 queries and joined each caption-index retrieval run with its already-saved generated-image judgment. The VLM retrieval score here judges the associated retrieved images, while the retrieved captions are retained as the context that was passed to the diffusion model.

| Index | Caption recovery@5 | Flat neighbours in top-50 | Recovery after reranking | VLM retrieval grade (0–2) | VLM nDCG@5 | Generation fidelity | Attributes / relations |
|---|---:|---:|---:|---:|---:|---:|---:|
| Flat | 100.0% | 100.0% | 100.0% | 1.14 | 0.870 | 4.20 | 3.90 |
| IVF-Flat | 98.0% | 98.0% | 98.0% | 1.10 | 0.875 | 3.60 | 3.60 |
| PQ | 26.0% | 76.0% | 76.0% | 0.90 | 0.746 | 4.00 | 3.80 |
| OPQ | 66.0% | 100.0% | 100.0% | 1.12 | 0.909 | 4.00 | 3.60 |
| IVF-PQ | 40.0% | 86.0% | 86.0% | 0.96 | 0.785 | 3.40 | 3.10 |

Across the 50 paired query/index rows, retrieval VLM grade and generation fidelity had a descriptive Spearman correlation of **0.415**. This is an interesting signal, not proof of causation: there are only ten queries, the generator is stochastic, and the same VLM is involved in both judgments. The more defensible conclusion is that the retrieval and generation measurements now line up in one table, making the downstream relationship inspectable rather than anecdotal.

The full joined report is generated at `outputs/phase5/retrieval-generation-link/report.html` when the local benchmark outputs are available.

## Generation failure categories

The generation-failure audit uses structured VLM responses and groups cases into a small, readable taxonomy:

| Category | Definition |
|---|---|
| Caption contamination | Retrieved captions introduce an object, attribute, action, or scene that was not requested and the generation follows it |
| Retrieval-context mismatch | The retrieved captions are about a nearby topic, but not the query's intended subject or setting |
| Action or relation loss | The main objects are present, but the requested action or spatial relationship is missing |
| Count loss | The generated image does not preserve the requested number of objects or people |

In the Q10 audit, 15 cases were selected for detailed review: 8 caption-contamination cases, 4 retrieval-context mismatches, 2 action/relation losses, and 1 count-loss case. These are **audit-case counts**, not population estimates.

## What this demonstrates

This project is not just “a chatbot with a vector database.” It demonstrates a complete, inspectable chain:

- a PyTorch/CLIP representation shared by text and images;
- exact and approximate FAISS index construction;
- memory, compression, latency, and recovery measurements;
- a mechanical decomposition of routing loss versus quantization misranking;
- a multimodal judge with structured outputs rather than free-form notes;
- a downstream test showing how retrieved caption context can affect image generation;
- a small web UI for comparing the same query across index families;
- reproducible JSON manifests, HTML reports, and visual case cards.

The key engineering habit is to preserve the diagnostic path. When PQ performs poorly, the report can answer whether the neighbour was omitted, misranked, or recovered by exact reranking. When generation fails, the audit can ask whether the failure came from contaminated or mismatched retrieved context.

## Limitations

1. Flat is treated as the retrieval reference. It is not an oracle for human semantic relevance.
2. The CLIP model is a baseline representation, not a universal vision-language embedding.
3. The VLM judge is useful for scalable inspection but can be inconsistent; structured output improves comparability, not truth.
4. The Q10 generation pilot is small and should be extended before making strong claims about index choice and generation quality.
5. The experiments use images and captions, not video. Temporal retrieval is a planned extension rather than completed work.
6. The COCO data and large generated outputs are kept out of the public repository; this document contains only a small curated gallery.

## Reproduction path

From the repository root, the main experiments are exposed through the `uv` CLI:

```powershell
uv sync --extra cu130
uv run --extra cu130 mmra build-indexes
uv run --extra cu130 mmra scaled-evaluate --sample-size 1000
uv run --extra cu130 mmra analyze-index-failures --sample-size 1000
uv run --extra cu130 mmra generate-benchmark --queries data/benchmarks/queries.json --limit 10
uv run --extra cu130 mmra analyze-generation-failures --input outputs/phase4/caption-generation-q10/results.json
uv run --extra cu130 mmra compare-web
```

The exact options can change as the project evolves; the committed source and `pyproject.toml` are authoritative. GPU execution uses CUDA when available, while the retrieval analysis itself can run on CPU.
