# Caption to Image Retrieval Pipeline

```mermaid
flowchart LR
    Q["Caption query"] --> T["CLIP text encoder"]
    T --> QT["Normalized text embedding"]

    I["COCO image set"] --> E["CLIP image encoder"]
    E --> IV["Normalized image embeddings"]

    QT --> S["Cosine similarity"]
    IV --> S
    S --> R["Rank all candidate images"]
    R --> K["Top-k retrieved images"]

    Q --> J["Multimodal judge"]
    K --> J
    J --> G["Graded semantic relevance"]
    G --> M["Recall / nDCG / success@k"]
```

## What this diagram means

- The query is a caption.
- Every candidate image already has a CLIP embedding.
- Retrieval scores are cosine similarities between the caption vector and each image vector.
- The top-k images go to a multimodal judge, which scores semantic relevance.
- Exact COCO pairing remains a sanity check, but semantic usefulness is the primary target.

See also: [Semantic Relevance Judge Protocol](./semantic_relevance_judge_protocol.md)
