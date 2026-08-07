# Index Failure Decomposition

## Summary

Explain why PQ, OPQ, and IVF-PQ lose Flat neighbours, then use a VLM to describe the visual consequence.

The implementation reuses the existing 5,000-image indexes, Q1000 manifest, original embeddings, CLIP encoder, and OpenAI client. No indexes are rebuilt, no new libraries are added, and no UI or database is introduced.

## Numerical Decomposition

Add one command:

```powershell
uv run --extra cu130 mmra analyze-index-failures
```

Fixed defaults:

- `top_k = 5`;
- candidate pool = top 50;
- IVF normal search uses `nprobe = 32`;
- IVF exhaustive comparison uses `nprobe = 128`;
- query set = Q1000;
- seed = 17.

For every query and index:

1. Retrieve Flat top-5 as the reference.
2. Retrieve the approximate index's top-5 and top-50.
3. Rerank its top-50 using the original, uncompressed image vectors.
4. For IVF-Flat and IVF-PQ, repeat with all 128 IVF lists searched.
5. Record which Flat neighbours were recovered or lost.

## Failure Labels

Assign one mechanical label to every lost Flat neighbour:

- **Routing omission:** missing with `nprobe=32`, but found when all 128 IVF lists are searched.
- **Quantized rank displacement:** present in the top-50 candidate pool and restored by exact reranking.
- **Severe quantization displacement:** still absent from the top-50 pool after full scanning.
- **Unexplained:** none of the previous rules apply.

Report per index:

- exact-neighbour recovery@5;
- Flat-neighbour coverage@50;
- recovery@5 after exact reranking;
- reranking gain;
- recovery@5 after exhaustive IVF search;
- routing gain;
- counts and percentages for each failure label.

## Reconstruction Error

For PQ, OPQ, and IVF-PQ:

- reconstruct all 5,000 stored vectors;
- build IVF-PQ's direct map in memory only;
- measure Euclidean distance between each original and reconstructed vector;
- report mean and p95 reconstruction error;
- compare average reconstruction error for recovered versus lost Flat neighbours.

No saved index is modified.

## VLM Semantic Audit

Audit 60 top-1 disagreement cases:

- 20 PQ cases;
- 20 OPQ cases;
- 20 IVF-PQ cases.

Case selection is deterministic:

- first select up to 10 cases where Flat retrieves the caption's source image but the approximate index does not;
- fill remaining slots from other top-1 disagreements using seed 17.

Each VLM request receives the caption, Flat top-1 image, and approximate-index top-1 image. It returns:

- preferred image: `flat`, `approximate`, or `tie`;
- severity: `harmless`, `minor`, or `major`;
- failure type: `object`, `action`, `attribute`, `count`, `relation`, `context`, `fine_detail`, or `other`;
- one short reason.

Use asynchronous calls with concurrency 5 and a persistent comparison cache.

## Outputs

Write `outputs/phase3/index-failure-decomposition/` containing:

- `summary.json`;
- `cases.json`;
- `report.html`;
- `images/` for the audit cases;
- `comparison-cache.json`, which remains local and uncommitted.

The HTML report contains an index-level decomposition table, failure-cause counts, reconstruction-error table, 60 visual comparison cards, and plain-language metric definitions.

## Tests

- One synthetic test for routing, displacement, and reranking labels.
- One report smoke test for the required tables and VLM fields.
- Real-run validation requires 1,000 queries, five indexes, 60 audit cases, valid identifiers, and no failed VLM calls.

## Assumptions

- Numerical conclusions use Q1000.
- VLM conclusions are qualitative examples, not population-frequency estimates.
- Candidate depth 50 is fixed.
- IVF exhaustive search means `nprobe=128`.
- Existing Q50 judgments remain unchanged.
- No index rebuilding, UI work, new dependencies, or elaborate test framework is included.
