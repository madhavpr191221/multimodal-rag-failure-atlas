# Retrieval-to-Generation Link: Worked Example

This document explains the Phase 5 experiment in concrete terms.

## Example query

Suppose the query is:

> **A dog running along a street.**

## 1. Encode the query

CLIP converts the sentence into a vector:

```text
“A dog running along a street”
        ↓
q in R^512
```

The same query vector is sent to all five caption indexes.

## 2. Retrieve captions

Each index searches the 5,000 stored caption vectors.

The results might look like this:

| Index | Example retrieved captions |
|---|---|
| Flat | “A dog running down a street”, “A dog near traffic”, ... |
| IVF-Flat | Similar results, perhaps missing one useful caption |
| PQ | “A dog playing in grass”, “A car on a street”, ... |
| OPQ | Mostly relevant dog/street captions |
| IVF-PQ | Some dog captions, but possibly unrelated street scenes |

Every retrieved caption also points to its associated COCO image.

## 3. Compare against Flat

Assume Flat returns these five image IDs:

```text
[12, 44, 91, 103, 208]
```

PQ returns:

```text
[12, 700, 44, 810, 999]
```

PQ recovered only two of Flat's five neighbours:

$$
\text{Recovery@5} = \frac{2}{5} = 40\%.
$$

Now inspect PQ's top-50 candidates. Suppose Flat IDs `91` and `103` appear at ranks 18 and 31. PQ has now found four of Flat's five neighbours somewhere in its candidate pool:

$$
\text{Flat-neighbour coverage@50} = \frac{4}{5} = 80\%.
$$

If we rescore those 50 candidates using the original, uncompressed embeddings and obtain:

```text
[12, 44, 91, 103, 700]
```

then:

```text
Recovery after exact reranking = 4 / 5 = 80%
```

This tells us that PQ did not completely lose the relevant images. It found most of them but ranked them poorly because its distances were approximate.

## 4. VLM judges the retrieved images

For each index, the multimodal judge receives:

```text
Query: “A dog running along a street.”

Image 1
Image 2
Image 3
Image 4
Image 5
```

The VLM looks at the image content, not the FAISS similarity score.

Suppose PQ receives these grades:

```text
[2, 1, 0, 1, 0]
```

The grades mean:

- `2`: highly relevant;
- `1`: semantically close, but not an exact match;
- `0`: irrelevant.

The mean VLM relevance grade is:

$$
\frac{2+1+0+1+0}{5}=0.8.
$$

Highly relevant precision is:

$$
\frac{2}{5}=40\%.
$$

nDCG also considers the positions of the grades, so a highly relevant image at rank 1 counts more than the same image at rank 5.

## 5. Generate an image from the retrieved captions

For PQ, the diffusion prompt becomes approximately:

```text
Create an image matching:

A dog running along a street.

Related descriptions:
1. A dog playing in grass.
2. A car driving down a street.
3. A dog near a road.
4. A person walking on a sidewalk.
5. A street with parked vehicles.
```

The original query remains the main instruction. The retrieved captions provide supporting context.

The diffusion model then generates an image from this prompt.

## 6. Judge the generated image

The generation judge receives:

```text
Original query: “A dog running along a street.”
Generated image: [generated image]
```

It scores:

- **query fidelity:** does the image show a dog running along a street?
- **attribute/relation fidelity:** is the dog actually on or near the street and running?
- **visual coherence:** does the image make visual sense?

The generated image is not compared pixel-by-pixel with a COCO image. Different images can correctly satisfy the same caption.

## 7. Join the retrieval and generation results

For this one example, the stored row might be:

| Query | Index | Retrieval grade | Recovery@5 | Generation fidelity |
|---|---|---:|---:|---:|
| Dog running along street | PQ | 0.8/2 | 40% | 3/5 |

The experiment repeats this for:

```text
10 queries × 5 indexes = 50 query/index rows
```

The rows are joined using:

```text
(query_id, index_family)
```

The final question is:

> When an index retrieves less relevant visual evidence, does its generated image also become less faithful to the original query?

## Why use Spearman correlation?

We have two scores for every query/index row:

1. a retrieval VLM relevance score from `0` to `2`;
2. a generation fidelity score from `1` to `5`.

We want to know whether better retrieval scores generally go together with better generation scores.

Spearman correlation is useful here for three reasons:

### The scores are rankings, not precise measurements

The VLM grades are ordered categories: `0 < 1 < 2`. The generation scores are also coarse ratings: `1` through `5`. A difference between `1` and `2` should not automatically be treated as exactly the same size as a difference between `4` and `5`.

Spearman correlation uses the **rank order** of the values rather than assuming that the numeric gaps are perfectly meaningful.

### The relationship may not be a straight line

Better retrieved evidence may improve generation quality up to a point and then stop helping. Spearman can detect a generally increasing or decreasing relationship without requiring a straight-line relationship.

### It is less sensitive to one unusual result

One strange generation or one unusually high VLM score is less likely to dominate the result than it would in a simple raw-score correlation.

In this experiment, the descriptive Spearman correlation across the 50 paired rows was:

```text
0.415
```

That means the two scores showed a moderate tendency to increase together. It does **not** prove that retrieval caused the generation result. The study has only ten queries, generation is stochastic, and the same type of multimodal judging is involved in both measurements.

The correct interpretation is:

> The linked experiment shows a measurable relationship between retrieved visual relevance and generation fidelity, but a larger controlled study would be needed to make a strong causal claim.
