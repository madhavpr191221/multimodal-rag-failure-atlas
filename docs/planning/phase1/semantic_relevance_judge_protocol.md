# Semantic Relevance Judge Protocol

## Purpose

This protocol defines how we score retrieval results when exact COCO pairing is too rigid for the research question. The judge must inspect the actual query caption and the actual retrieved images.

## Inputs

- query caption
- top-k retrieved images
- optional model-produced captions or metadata, if they are explicitly part of the artifact under review

The judge must not rely on filenames, embeddings, or scores alone.

## Output labels

Use a simple graded scale:

- `2` = highly relevant
- `1` = partially relevant or semantically close
- `0` = irrelevant

If the judge cannot inspect the image content, the item is unjudgeable and must be excluded rather than guessed.

## Judging rules

- The judge must be multimodal.
- The judge sees the caption and the image pixels.
- Semantic similarity is the primary target, not exact COCO identity.
- Exact COCO pair recovery remains a sanity check, not the only notion of success.
- A result can be semantically useful even when it is not the paired COCO image.

## Suggested metrics

Use graded relevance to compute:

- `precision@k`
- `success@k`
- `nDCG@k`
- optional graded `recall@k` when multiple positives are defined

## Notes

This protocol is intentionally small. It is meant to keep the retrieval benchmark focused on semantic usefulness without turning the project into a sprawling evaluation stack.
