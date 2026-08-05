# Phase 2  -  Hard-Query Failure Benchmark

## 1. Phase Summary

**Phase identifier:** MMRA-P2
**Working title:** Hard-query stress test for multimodal retrieval
**Goal:** characterize where caption-to-image retrieval fails when the query is deliberately difficult
**Retrieval rule:** keep the base retrieval system fixed during this phase
**Judge rule:** judge after retrieval, not before

This phase is about failure analysis, not model shopping. The point is to learn which query types break the current CLIP + in-memory vector search pipeline and why.

## 2. What We Are Testing

We are testing a simple pipeline:

1. input a caption
2. retrieve top-k candidate images
3. judge those retrieved images with a multimodal model
4. label the failure mode, if any

The output should make it obvious whether the problem is:

- retrieval missed the right image entirely
- retrieval found something nearby but not semantically right
- retrieval got confused by a hard query structure
- the judge thinks the result is better or worse than the raw similarity score suggests

## 3. Core Question

> For hard captions, where does caption-to-image retrieval fail, and what kind of failure is it -

## 4. Hard-Query Taxonomy

The benchmark should include a small curated set of query types.

### 4.1 Exact or near-exact queries

These are the easiest controls.

Examples:
- "A dog running through grass"
- "A man holding a tennis racket"
- "A white sheep standing in a field"

Purpose:
- confirm the baseline is not broken
- verify the judge pipeline works
- provide easy reference points

### 4.2 Attribute swap queries

Change one key attribute while keeping the object fixed.

Examples:
- "A black dog jumping over a fence"
- "A red bus on a street"
- "A small plane on a runway"

Failure mode expected:
- retrieval focuses on object identity and ignores the swapped attribute

### 4.3 Count mismatch queries

Use number words or plural forms that matter.

Examples:
- "Two people riding bikes"
- "Three birds sitting on a wire"
- "A single person standing next to a car"

Failure mode expected:
- retrieval matches the object class but misses the count

### 4.4 Relation and spatial queries

The object is there, but the relationship matters.

Examples:
- "A dog under a table"
- "A person sitting next to a bicycle"
- "A bottle on top of a book"

Failure mode expected:
- retrieval picks images with the right objects but wrong layout

### 4.5 Background trap queries

The scene background is misleading or too dominant.

Examples:
- "A surfer on a beach at sunset"
- "A cow standing in a grassy field"
- "A person walking on a road in the rain"

Failure mode expected:
- retrieval follows the scene and not the main object

### 4.6 Occlusion and partial-view queries

The object is partially hidden, cropped, blurred, or small.

Examples:
- "A partially visible bicycle behind a fence"
- "A person seen through a window"
- "A small dog in the corner of the image"

Failure mode expected:
- retrieval misses the target because the visual evidence is weak

### 4.7 Ambiguous queries

The caption can map to multiple image types.

Examples:
- "A man with a bat"
- "A person in a field"
- "A child on a board"

Failure mode expected:
- retrieval spreads across several plausible meanings

### 4.8 Rare or awkward queries

These stress the embedding space more aggressively.

Examples:
- unusual object combinations
- uncommon activities
- domain-specific language
- captions with negation or qualifiers

Failure mode expected:
- semantic drift, hubness, or a collapse to generic images

## 5. Query Set Design

### 5.1 Source of truth

Use a single `queries.json` file as the benchmark source of truth. The file should live under `data/benchmarks/` so it is treated like experiment data, not code.

Recommended path:
- `data/benchmarks/queries.json`

### 5.2 Suggested JSON shape

Keep the file human-editable and machine-readable:

```json
{
  "benchmark_id": "mmra-phase2-hard-queries",
  "version": 1,
  "dataset": "coco",
  "queries": [
    {
      "id": "control-dog-grass-001",
      "query": "A dog running through grass",
      "category": "control",
      "difficulty": "easy",
      "expected_failure": "none",
      "gold_image_ids": [12345],
      "source": "manual",
      "notes": "Sanity check for normal caption-to-image retrieval."
    }
  ]
}
```

### 5.3 Recommended fields

Each query entry should support:
- `id` for stable references in reports and dashboards
- `query` for the caption text itself
- `category` for the coarse failure bucket
- `difficulty` for easy / medium / hard stratification
- `expected_failure` for the primary failure hypothesis
- `gold_image_ids` for exact-control queries when a reference image exists
- `source` for provenance such as `manual`, `coco-derived`, or `sugarcrepe-derived`
- `notes` for short human guidance

Optional fields we can add later without breaking the format:
- `sub_category`
- `negative_constraints`
- `semantic_target`
- `aliases`
- `perturbations`

### 5.4 Selection rules

A query should be included only if it is:
- understandable by a human without extra context
- likely to trigger a distinct failure mode
- useful for comparing retrieval behavior across versions
- stable enough to survive future model upgrades without becoming meaningless

### 5.5 Design principle

Keep the query set data-first and versioned. If query generation becomes procedural later, we can add a small script to emit `queries.json`, but the benchmark should still read from JSON, not from Python code.

## 6. Retrieval and Judging Protocol

### 6.1 Retrieval

For each query:
- retrieve top-k images with the current caption-to-image system
- keep the model, embeddings, index, and k fixed for the phase
- record rank and similarity score

### 6.2 Judging

After retrieval:
- pass the query caption plus the retrieved images to the multimodal judge
- ask the judge to score each retrieved image
- ask for a short reason and a failure tag when possible

### 6.3 Judging labels

Use a small label set:
- highly relevant
- semantically close
- irrelevant

Optional failure tags:
- wrong object
- wrong attribute
- wrong count
- wrong relation
- background match only
- ambiguous query
- partial evidence
- domain drift

### 6.4 Why this order matters

Retrieval must happen first so we can measure the actual search result set. Judging is a second step because the goal is to inspect what the retriever returned, not to use the judge to influence retrieval.

## 7. What Gets Measured

### 7.1 Retrieval metrics

- top-k exact retrieval overlap when a reference exists
- rank of the expected image if the benchmark has one
- mean reciprocal rank
- recall@k where a relevant target exists

### 7.2 Semantic metrics

- judge grade counts
- semantic Recall@k
- semantic nDCG@k
- fraction of highly relevant results in top-k
- fraction of irrelevant results in top-k

### 7.3 Failure metrics

- failure rate by query category
- failure rate by top-k position
- failure rate by judge tag
- mismatch between similarity score and judge score

## 8. Required Outputs

1. A versioned query set.
2. A failure taxonomy.
3. A retrieval-and-judge report per query.
4. A summary table by query category.
5. A small visual browser view for inspection.
6. A CSV or JSON export for later analysis.
7. A short written readout of the worst failure modes.

## 9. Acceptance Criteria

### AC1  -  Query coverage

The benchmark contains hard queries from at least five categories.

### AC2  -  Retrieval first

The browser and report show retrieval results before judgments are applied.

### AC3  -  Semantic judge

Each retrieved image gets a semantic label and a short reason when the judge is enabled.

### AC4  -  Failure tagging

At least one failure tag can be assigned to each judged result when appropriate.

### AC5  -  Category analysis

Results are aggregated by query category.

### AC6  -  Simple report

The phase produces a readable report without requiring notebook execution.

### AC7  -  Repeatability

The query set, judge prompt, and retrieval configuration are saved.

### AC8  -  Minimal scope

This phase does not require ANN indexing, reranking, generation, or a distributed vector database.

## 10. Definition of Done

- the hard-query taxonomy is written down
- the query set is saved in the repo
- retrieval and judging are separated in the workflow
- the report shows which queries fail and how
- the browser can inspect top-k results and their judged labels
- the benchmark is reproducible from the saved files

## 11. Jira-Style Story

**Epic key:** MMRA-2
**Epic name:** Hard-query multimodal retrieval failure benchmark

### User story

**As a** researcher trying to understand multimodal retrieval,
**I want** a curated hard-query benchmark with multimodal judging,
**so that** I can see which semantic failures the retriever makes and why.

### Example subtasks

- MMRA-201: define hard-query taxonomy
- MMRA-202: create benchmark query list
- MMRA-203: write judge rubric for failure tags
- MMRA-204: generate per-query retrieval reports
- MMRA-205: build a simple browser review page
- MMRA-206: write the phase-2 summary

## 12. Phase Exit Gate

Move to the next phase only when the benchmark clearly shows:
- which query categories are easy
- which query categories fail
- whether failures are caused by object, attribute, relation, or background mismatch
- whether the judge agrees with the retriever ranking or not

## 13. Notes

- Keep the benchmark small first.
- Prefer clarity over large coverage.
- Hard queries matter more than volume.
- Do not let the judge become the retriever.
