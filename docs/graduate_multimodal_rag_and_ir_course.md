# Retrieval, Memory, and Evidence for Multimodal AI

## A Graduate-Level Course in Information Retrieval and Retrieval-Augmented Generation

> **Emphasis:** image, video, audio, and multimodal systems  
> **Textual IR:** rigorous but compact foundation  
> **Duration:** 24 weeks, two terms  
> **Mode:** theory + systems + failure-driven laboratories  
> **Primary outcome:** a research-quality, hiring-facing multimodal retrieval portfolio

---

## 1. Course thesis

Retrieval-augmented generation (RAG) is not a vector database followed by a prompt. It is a system for selecting, ordering, transforming, and using external evidence under limits on compute, latency, context, and supervision.

This course treats retrieval as the central object of study:

$$
q \longmapsto C_k(q) \longmapsto \pi(C_k) \longmapsto E \longmapsto y,
$$

where a query $q$ produces candidates $C_k$, a ranker orders them via $\pi$, an evidence constructor forms $E$, and a downstream model produces $y$. The downstream output may be an answer, caption, temporal localization, edited image, generated sound, action, or prediction.

Text retrieval supplies the cleanest mathematical foundation, but the centre of gravity here is perceptual evidence:

- images and regions;
- video clips, shots, tracks, and moments;
- speech, music, acoustic events, and speakers;
- multimodal documents containing prose, tables, figures, and page layout;
- episodic and structured memories for agents and world models.

The recurring research question is:

> **What evidence should be retrieved, at what granularity, by which mechanism, and how do we know when the system failed?**

### The system under study

```mermaid
flowchart LR
    Q["Query: text, image, video, or audio"] --> U["Query understanding"]
    U --> R["High-recall retrieval"]
    R --> K["Candidate set"]
    K --> RR["Reranking and fusion"]
    RR --> EC["Evidence construction"]
    EC --> G["Generator or decision model"]
    G --> V["Verification and attribution"]
    V --> O["Output"]

    I["Indexes and structured memory"] --> R
    T["Telemetry and judgments"] --> U
    T --> R
    T --> RR
    T --> V
```

The course deliberately separates these components. End-to-end answer accuracy alone cannot tell us whether retrieval, ranking, evidence assembly, generation, or evaluation failed.

---

## 2. Who this course is for

The intended student already knows undergraduate machine learning and is comfortable implementing models in PyTorch. This is not a package-oriented “build a chatbot” course.

### Required background

- linear algebra: inner products, projections, eigendecompositions, SVD;
- probability and statistics: random variables, expectation, estimation, confidence intervals;
- optimization: gradient descent, regularization, constrained objectives;
- deep learning: transformers, CNNs or vision transformers, contrastive learning;
- algorithms: hashing, trees, graphs, priority queues, asymptotic analysis;
- practical PyTorch, data loading, experiment tracking, and profiling.

### Helpful but taught when needed

- signal processing: sampling, Fourier transforms, spectrograms;
- image geometry and video representations;
- learning-to-rank;
- distributed systems and approximate nearest-neighbour (ANN) indexes;
- human relevance assessment.

---

## 3. Learning outcomes

By the end, the student should be able to:

1. derive and implement core lexical, dense, late-interaction, and reranking methods;
2. distinguish candidate generation, scoring, ranking, evidence selection, and generation;
3. design retrieval units for text, images, regions, video moments, tracks, and audio events;
4. train and diagnose cross-modal embedding spaces;
5. select exact or approximate indexes using measured recall–latency–memory trade-offs;
6. evaluate rankings with binary, graded, temporal, spatial, and multimodal relevance judgments;
7. build image-, video-, and audio-centred RAG pipelines without reducing every modality to captions;
8. compare vector, lexical, hybrid, structured, and reasoning-guided retrieval fairly;
9. localize failures to the correct system component;
10. test robustness under viewpoint, temporal, acoustic, lexical, and corpus shifts;
11. report uncertainty, cost, and negative results honestly;
12. produce a reproducible research artifact with a clear claim and defensible evidence.

---

## 4. Mathematical and systems spine

### 4.1 Retrieval and ranking

Given corpus $\mathcal D=\{d_1,\ldots,d_N\}$, candidate retrieval returns

$$
C_k(q)=\operatorname{TopK}_{d\in\mathcal D} s_0(q,d), \qquad k\ll N.
$$

A more expensive ranker assigns $s_1(q,d)$ only to $d\in C_k(q)$. A multimodal system may have different query and item spaces:

$$
q\in\mathcal X_a,\qquad d\in\mathcal X_b,\qquad a\neq b.
$$

Examples include text-to-image, image-to-video, humming-to-music, and audio-to-video retrieval.

### 4.2 Representation learning

For paired observations $(x_i,y_i)$, dual encoders learn

$$
z_i^x=f_\theta(x_i),\qquad z_i^y=g_\phi(y_i),
$$

often using a symmetric contrastive objective. One direction is

$$
\mathcal L_{x\rightarrow y}
=-
\frac{1}{B}\sum_{i=1}^{B}
\log
\frac{\exp(\operatorname{sim}(z_i^x,z_i^y)/\tau)}
{\sum_{j=1}^{B}\exp(\operatorname{sim}(z_i^x,z_j^y)/\tau)}.
$$

This convenient formulation creates important assumptions about negatives, batch composition, paired-data quality, and the geometry of relevance. The course repeatedly attacks those assumptions.

### 4.3 Retrieval is constrained optimization

Operationally, system choice is multi-objective:

$$
\max_{\mathcal S}\quad
Q(\mathcal S)
-\lambda_L L(\mathcal S)
-\lambda_M M(\mathcal S)
-\lambda_C C(\mathcal S),
$$

where $Q$ is task quality, $L$ latency, $M$ memory, and $C$ monetary or energy cost. A system that gains 0.3 NDCG points while multiplying latency by twenty may be worse for the intended use.

---

## 5. Evaluation toolbox

Metrics are models of user utility. Every report must state the retrieval unit, relevance definition, cutoff, aggregation rule, and uncertainty estimate.

### 5.1 Core ranking metrics

For query $q$, precision and recall at cutoff $k$ are

$$
P@k=\frac{|R_q\cap C_k(q)|}{k},
\qquad
R@k=\frac{|R_q\cap C_k(q)|}{|R_q|}.
$$

If $r_q$ is the rank of the first relevant item,

$$
\operatorname{MRR}=\frac{1}{|Q|}\sum_{q\in Q}\frac{1}{r_q}.
$$

With graded relevance,

$$
\operatorname{DCG}@k
=\sum_{i=1}^{k}\frac{2^{\mathrm{rel}_i}-1}{\log_2(i+1)},
\qquad
\operatorname{NDCG}@k=\frac{\operatorname{DCG}@k}{\operatorname{IDCG}@k}.
$$

Average precision, mean average precision, and recall–precision curves complete the basic suite.

### 5.2 Perceptual and structured relevance

Binary item labels are insufficient for many multimodal tasks. The course adds:

- bidirectional Recall@K for image–text and audio–text retrieval;
- temporal intersection over union (tIoU), Recall@K at tIoU thresholds, and mean IoU;
- spatial IoU and region grounding accuracy;
- track-level identity and temporal consistency;
- segment coverage and boundary error;
- diversity, redundancy, and near-duplicate rates;
- calibration and selective-risk curves;
- evidence precision, evidence recall, citation correctness, and answer faithfulness;
- path recall, nodes expanded, and recovery after early pruning for tree retrieval;
- p50/p95/p99 latency, peak memory, index-build time, and cost per successful query.

### 5.3 Evaluation rules used throughout

- Report macro and micro averages when query groups differ in size.
- Slice by difficulty and nuisance factor; never hide failures in one aggregate.
- Use paired bootstrap confidence intervals or an appropriate paired test.
- Evaluate retrieval separately from the downstream generator.
- Include an oracle-evidence condition and a no-retrieval condition.
- Compare at matched candidate budgets, context budgets, and—when meaningful—latency or cost.
- Manually audit labels and “false positives”; incomplete judgments are common.

---

## 6. Twenty-four-week syllabus

Each week contains a theory seminar, a paper discussion, and a laboratory or design review. Weeks 1–4 build the compact textual foundation. Weeks 5–24 are predominantly perceptual and multimodal.

## Term I — Retrieval foundations and perceptual representations

### Week 1 — Retrieval as a statistical decision system

**Theory:** corpus, query, item, relevance, gain, user utility; retrieval versus ranking; offline versus online evaluation; pooling and incomplete judgments. Precision, recall, MRR, AP, MAP, DCG, NDCG, calibration, and significance testing.

**System question:** what is the retrievable unit—a document, page, image, region, shot, clip, track, waveform window, or event?

**Failure focus:** a metric improves while the user-visible task becomes worse.

### Week 2 — Classical textual retrieval, briefly but properly

**Theory:** inverted indexes, postings, Boolean retrieval, TF–IDF, BM25, term saturation, document-length normalization, fielded search, phrase queries, stemming, query expansion.

BM25 provides a lexical score of the form

$$
s(q,d)=\sum_{t\in q}\operatorname{IDF}(t)
\frac{f(t,d)(k_1+1)}
{f(t,d)+k_1\left(1-b+b|d|/\operatorname{avgdl}\right)}.
$$

**Failure focus:** rare entities, exact numbers, misspellings, vocabulary mismatch, and OCR noise.

### Week 3 — Dense retrieval, supervision, and embedding geometry

**Theory:** bi-encoders, metric learning, contrastive losses, temperature, hard-negative mining, false negatives, domain adaptation, cosine versus inner product, normalization, anisotropy, hubness, intrinsic dimensionality.

**Failure focus:** semantic similarity is not task relevance; shortcut features and neighbourhood instability.

### Week 4 — Reranking, late interaction, fusion, and ANN systems

**Theory:** cross-encoders; pointwise, pairwise, and listwise objectives; late interaction; reciprocal-rank fusion; score calibration. Exact search, product quantization, inverted-file indexes, graph indexes such as HNSW, and recall–latency trade-offs.

**Failure focus:** candidate starvation. A reranker cannot recover an item excluded by the first stage.

### Week 5 — Classical image retrieval and geometric verification

**Theory:** global descriptors, colour and texture histograms, local keypoints and descriptors, bag of visual words, VLAD, Fisher vectors, inverted files for visual words, spatial verification, copy detection.

**Why it remains relevant:** local evidence and geometric consistency solve problems that a single global embedding can obscure.

**Failure focus:** repeated patterns, burstiness, crops, scale, rotation, viewpoint, and near duplicates.

### Week 6 — Deep image embeddings and instance retrieval

**Theory:** supervised metric learning, triplet and proxy objectives, pooling, multi-scale descriptors, self-supervised features, fine-grained versus category-level relevance.

**Failure focus:** background dominance, texture bias, class collapse, long-tail instances, and domain shift.

### Week 7 — Vision–language retrieval

**Theory:** CLIP-style dual encoders, symmetric contrastive training, prompt sensitivity, dataset scale, weak captions, zero-shot transfer, SigLIP-style loss variants, multilingual alignment.

**Experiments:** text-to-image and image-to-text retrieval must both be reported; they are not interchangeable.

**Failure focus:** compositionality, counting, spatial relations, negation, typography, demographic bias, and caption leakage.

### Week 8 — Regions, objects, documents, and fine-grained visual evidence

**Theory:** region–phrase alignment, object-centric memories, patch-token retrieval, multi-vector image representations, OCR-aware and layout-aware retrieval, tables and figures, visual-document QA.

**Failure focus:** the correct image is retrieved but the relevant region is missed; figure-caption mismatch; chart values and legends are separated.

### Week 9 — Video representation and retrieval units

**Theory:** frames, shots, clips, tubelets, tracks, scenes, and events; temporal sampling; 2D/3D encoders; frame pooling versus temporal models; shot-boundary detection; keyframes; multimodal video metadata.

**Failure focus:** a useful two-second event is diluted inside a two-minute clip.

### Week 10 — Text–video retrieval and temporal grounding

**Theory:** global video–text retrieval, proposal-based and proposal-free moment retrieval, boundary regression, temporal pyramids, query-conditioned localization, tIoU-sensitive evaluation.

**Failure focus:** action order, duration bias, background correlation, near-miss temporal windows, and ambiguous natural-language boundaries.

### Week 11 — Long-video retrieval and episodic memory

**Theory:** hierarchical temporal indexes, coarse-to-fine search, event segmentation, recurrent querying, long-context video models, episodic and egocentric memory, object persistence.

**Failure focus:** transient evidence, identity switches, camera cuts, repeated actions, state changes, and retrieval across distant moments.

### Week 12 — Term I synthesis: retrieval failure atlas

Student teams present controlled perturbation studies spanning text, images, and video. The emphasis is not the leaderboard score but a causal account of failure.

Required synthesis:

$$
\text{nuisance factor}
\rightarrow
\text{representation change}
\rightarrow
\text{ranking change}
\rightarrow
\text{downstream consequence}.
$$

## Term II — Audio, multimodal RAG, structure, and reliable systems

### Week 13 — Audio and speech retrieval foundations

**Theory:** waveform sampling, STFT, mel spectrograms, time–frequency resolution, audio windows, acoustic-event retrieval, query-by-example, dynamic time warping, speech content versus acoustic identity.

**Failure focus:** loudness, background noise, reverberation, codec artifacts, overlapping events, and window-boundary truncation.

### Week 14 — Language–audio, speaker, and music retrieval

**Theory:** CLAP-style audio–text contrastive learning, audio caption supervision, speaker embeddings, content-based music retrieval, query by humming, rhythm/timbre/genre representations, metric choice across audio domains.

**Failure focus:** transcription shortcuts, polysemy in acoustic descriptions, source separation, culturally narrow music labels, and speaker–content leakage.

### Week 15 — Audio–visual correspondence and event localization

**Theory:** synchrony, cross-modal correspondence, audio-visual source localization, event co-occurrence, negative sampling across time, speech–face association, missing-modality training.

**Failure focus:** visually plausible but silent objects, off-screen sources, dubbing, temporal offsets, and spurious co-occurrence.

### Week 16 — Multimodal alignment and fusion

**Theory:** shared versus modality-specific spaces, early/late/intermediate fusion, cross-attention, mixture-of-experts, multi-vector retrieval, modality routing, score normalization, rank fusion, missing and contradictory modalities.

**Failure focus:** modality dominance and “agreement” caused by shared dataset shortcuts rather than shared semantics.

### Week 17 — RAG architectures and evidence construction

**Theory:** retrieve-then-read, retrieve-then-generate, retrieval during decoding, query rewriting, iterative retrieval, multi-hop retrieval, context packing, deduplication, diversity, evidence compression, citation and provenance.

**Multimodal design:** decide whether the generator receives raw media, features, crops, clips, transcripts, captions, structured metadata, or a mixture.

**Failure focus:** correct evidence retrieved but destroyed by lossy conversion or context assembly.

### Week 18 — Image- and document-centred multimodal RAG

**Theory:** page-image retrieval, OCR and layout channels, figure and table retrieval, region crops, visual question answering with external memory, retrieval-augmented image captioning and generation.

**Failure focus:** OCR-only systems miss visual evidence; vision-only systems miss exact text; page retrieval hides region-level errors.

### Week 19 — Video RAG and temporal evidence construction

**Theory:** long-video question answering, hierarchical clip retrieval, event graphs, transcript–frame fusion, temporal evidence packing, multi-clip reasoning, causal order and state tracking.

**Failure focus:** answer leakage from transcripts, correct clip with wrong temporal order, redundant frames consuming the context budget, and unsupported temporal inference.

### Week 20 — Audio RAG and retrieval-conditioned generation

**Theory:** spoken-document retrieval, acoustic-event QA, music and sound libraries, retrieval-augmented speech/audio generation, exemplar selection, provenance for non-text evidence.

**Failure focus:** the system answers from transcripts without hearing the audio; retrieval changes style but not factual grounding; perceptually similar evidence is semantically wrong.

### Week 21 — Structured, graph, and “vectorless” retrieval

**Theory:** SQL and metadata retrieval, knowledge-graph traversal, document trees, best-first and beam search, learned heuristics, stopping and recovery, structure-aware segmentation, reasoning-guided navigation.

**PageIndex case study:** inspect the open system’s hierarchical document index and LLM-guided tree search. Treat “no chunking” as “no fixed-size chunking”: the document still has natural retrievable units. Compare vendor claims only through controlled experiments.

**Hybrid hypothesis:** vectors may efficiently select documents while structural search localizes evidence within them.

**Failure focus:** malformed hierarchy, lossy node summaries, early pruning, path instability, sequential decision errors, and LLM cost.

### Week 22 — Robustness, adversaries, fairness, and privacy

**Theory:** retrieval poisoning, near-duplicate flooding, prompt injection in retrieved evidence, membership and inversion risks, copyright and provenance, bias in relevance labels and embeddings, adversarial patches/audio, index update attacks.

**Failure focus:** the generator follows malicious evidence; sensitive examples are retrieved; apparent demographic performance gaps are hidden by macro averages.

### Week 23 — Production systems and observability

**Theory:** ingestion and versioning, index freshness, caching, sharding, filtering, access control, incremental updates, p95/p99 latency, backpressure, fallbacks, tracing, cost models, canaries, drift monitoring, rollback.

Every production trace should make this decomposition inspectable:

```text
query → routing → candidates → scores → reranked evidence
      → packed context → model output → citations → verification
```

**Failure focus:** silent index staleness, embedding-version mismatch, access-control leaks, tail latency, and evaluation/production skew.

### Week 24 — Research frontiers and capstone defense

**Topics:** differentiable retrieval; retrieval-augmented training; multimodal external memory; continual and personalized retrieval; active retrieval; learned indexes; memory for embodied agents and world models; retrieval for 3D and spatial reasoning; adaptive computation; evaluation without complete judgments.

The final defense must answer:

1. What claim did you test?
2. What are the strongest baselines?
3. Which component caused each observed gain?
4. Under what distribution does the claim fail?
5. What would falsify your interpretation?

---

## 7. Laboratory sequence: 29 focused investigations

Labs are deliberately small and cumulative. Use direct implementations where they expose the mechanism; libraries may be used for infrastructure after the baseline is understood.

### Text and general retrieval

1. **Judgment laboratory:** create binary and graded relevance labels; measure assessor disagreement.
2. **Metric laboratory:** implement MRR, AP, MAP, DCG, and NDCG with tests and pathological rankings.
3. **Inverted index:** implement postings, phrase lookup, TF–IDF, and BM25.
4. **Dense baseline:** train or adapt a small bi-encoder and compare exact nearest neighbours.
5. **Hard negatives:** compare random, in-batch, lexical, and mined negatives; audit false negatives.
6. **Reranking:** measure cross-encoder gains conditional on first-stage recall.
7. **ANN audit:** plot recall against latency, memory, and index-build time.

### Image and visual-document retrieval

8. **Local versus global:** compare local-feature matching with a global deep descriptor under crops and viewpoint changes.
9. **Image embedding geometry:** measure anisotropy, hubness, neighbourhood overlap, and intrinsic dimensionality.
10. **CLIP retrieval:** evaluate both text-to-image and image-to-text directions with query slices.
11. **Compositional stress test:** construct minimal pairs for colour, count, negation, and spatial relation.
12. **Region retrieval:** retrieve patches or proposals and compare against whole-image ranking.
13. **Visual-document retrieval:** compare OCR text, page images, and fused representations on figures and tables.

### Video retrieval

14. **Sampling study:** quantify how frame rate and clip length affect transient-event recall.
15. **Shot and event units:** compare fixed windows, shots, and learned/event boundaries.
16. **Text-to-video baseline:** benchmark pooled frames against a temporal representation.
17. **Moment retrieval:** implement temporal proposals or boundary prediction and report tIoU curves.
18. **Long-video hierarchy:** build coarse-to-fine retrieval and measure compute saved versus evidence lost.
19. **Temporal perturbations:** reverse, shuffle, repeat, or delay events to reveal order-insensitive models.

### Audio and audio–visual retrieval

20. **Spectral baseline:** implement windowing and mel features; retrieve acoustic events by example.
21. **Audio–text retrieval:** evaluate a contrastive model with acoustic and linguistic query slices.
22. **Noise and codec robustness:** corrupt queries and corpus items separately.
23. **Speaker/content disentanglement:** test whether “similarity” follows identity or speech content.
24. **Audio–visual synchronization:** retrieve matching segments after controlled temporal offsets.

### RAG, structure, and reliability

25. **Evidence ablation:** compare no retrieval, oracle evidence, retrieved evidence, and adversarial evidence.
26. **Context packing:** compare top-score, diversity-aware, temporal, and structure-aware packing.
27. **Vector versus tree:** compare dense, lexical, hybrid, and reasoning-guided tree retrieval at matched budgets.
28. **Poisoning laboratory:** inject distractors, near duplicates, and instructions; measure retrieval and generation separately.
29. **Observability drill:** reproduce a regression using only stored traces, then design an alert that would have caught it.

Each lab report contains: hypothesis, data and judgments, method, baselines, metric definition, uncertainty, failure gallery, compute/cost table, and the next discriminating experiment.

---

## 8. Six cumulative portfolio projects

### Project 1 — Retrieval Evaluation Workbench

Build a modality-agnostic evaluator supporting ranked lists, graded judgments, query slices, bootstrap intervals, latency, and failure galleries. Validate it on text and at least one perceptual modality.

**Hiring signal:** experimental hygiene and evaluation engineering.

### Project 2 — Image Retrieval Failure Atlas

Compare lexical metadata, a vision–language encoder, an image encoder, and optional reranking. Create controlled shifts for viewpoint, crop, illumination, count, text-in-image, compositional relations, and rare instances.

**Required artifact:** interactive neighbour browser plus a short research memo explaining at least three distinct failure mechanisms.

### Project 3 — Temporal Evidence Retriever

Build text-to-video retrieval and moment localization over long videos. Compare fixed windows, shot-aware segments, and hierarchical coarse-to-fine search.

**Required artifact:** timeline visualization showing ground truth, candidates, scores, selected evidence, and downstream answer.

### Project 4 — Audio and Audio–Visual Memory

Retrieve sounds by text and example audio, then add visual context. Separate speech content, speaker identity, acoustic event, and scene correspondence.

**Required artifact:** a robustness report covering noise, temporal offset, missing modality, and misleading visual context.

### Project 5 — Multimodal RAG Under Evidence Corruption

Construct a system that answers questions from images, video, or audio evidence. Evaluate oracle, clean retrieval, missing evidence, partially relevant evidence, contradictory evidence, and malicious evidence.

**Required artifact:** component-level attribution of error—retrieval, ranking, packing, generation, or verification.

### Project 6 — Vector, Hybrid, and Structural Retrieval Shootout

On a corpus of image-rich long documents, compare:

1. BM25/OCR retrieval;
2. dense text or page-image retrieval;
3. hybrid retrieval plus reranking;
4. a hierarchical, PageIndex-style reasoning retriever;
5. an optional vector-at-corpus/tree-within-document hybrid.

Match evidence and inference budgets. Report evidence recall, NDCG, path stability, latency, token use, and downstream faithfulness. Do not accept a benchmark’s answer score as a retrieval score.

**Hiring signal:** mature system comparison rather than allegiance to one architecture.

---

## 9. Capstone options

Choose one. A capstone is a small research project, not a product demo.

### A. Multimodal Retrieval Failure Observatory

Create a reproducible platform for perturbing queries and corpus items across image, video, and audio retrieval. Study how geometry, ranking, and downstream generation respond. The main contribution is a defensible taxonomy and measurement protocol.

### B. Long-Video Episodic Memory for Question Answering

Build a hierarchical memory of events, objects, speakers, and state changes. Compare flat clip search with coarse-to-fine, graph, or recurrent retrieval. Emphasize transient evidence and multi-event questions.

### C. Structure-Aware RAG for Scientific and Visual Documents

Represent papers as text, page images, sections, figures, tables, and cross-references. Compare flat chunks with natural units and reasoning-guided navigation. Audit hierarchy and summary failures.

### D. Audio–Visual Retrieval for Perceptual Grounding

Retrieve events using text, image/video, and audio queries. Study off-screen sound, synchronization, source identity, missing modalities, and contradictory cues. A strong version retrieves temporal regions rather than whole files.

### E. Retrieval-Augmented Visual World Model

Retrieve similar past observations, trajectories, object states, or video segments to condition future prediction or action selection in a simulator. Compare perceptual similarity with task-relevant retrieval, and test whether retrieved memories improve rare-event prediction without copying irrelevant dynamics.

### Capstone acceptance criteria

- one precise, falsifiable research question;
- at least one cheap baseline and one strong baseline;
- a justified retrieval unit and relevance definition;
- component-wise and end-to-end metrics;
- matched budgets and ablations;
- uncertainty estimates and per-slice analysis;
- a failure taxonomy with representative cases;
- a reproducible repository, model/data card, and experiment ledger;
- an 8–12 page paper-style report;
- a live or recorded demo that exposes evidence and failure, not just final answers.

---

## 10. Failure taxonomy used across the course

| Layer | Typical failure | Multimodal example | Diagnostic |
|---|---|---|---|
| Data | weak or wrong pairing | stock caption describes only one object | audit positive pairs; relabel a sample |
| Unitization | evidence crosses boundaries | sound begins in one window and ends in another | boundary perturbation and coverage |
| Query | underspecified intent | “the red car” appears in many shots | query facets and ambiguity labels |
| Representation | nuisance dominates | viewpoint changes nearest neighbours | controlled invariance tests |
| Alignment | modalities share shortcuts | audio–video match by recording environment | counterfactual cross-pairing |
| Index | ANN misses true neighbours | compressed index drops rare instances | exact-search oracle |
| Candidate retrieval | low recall | correct video never reaches reranker | candidate Recall@K |
| Ranking | wrong top ordering | relevant region buried below scenic matches | NDCG and pairwise audit |
| Fusion | one modality dominates | transcript overrides visible contradiction | modality ablations |
| Structure | wrong hierarchy or pruning | figure lives under an unrelated generated summary | path recall and tree audit |
| Packing | redundancy consumes context | 20 near-identical frames hide later evidence | coverage/diversity metrics |
| Generation | evidence ignored or distorted | answer contradicts retrieved clip | oracle-evidence and attribution tests |
| Verification | unsupported output passes | fluent caption invents an unseen event | claim–evidence entailment audit |
| Operations | stale or mismatched index | old embeddings queried by new encoder | versioned traces and canaries |
| Security | corpus poisons behavior | retrieved page contains tool instructions | content isolation and attack set |

### Error propagation

A useful decomposition is

$$
P(\text{correct output})
=P(E^\star\in C_k)
\,P(E^\star\text{ selected}\mid E^\star\in C_k)
\,P(y^\star\mid E^\star\text{ supplied}).
$$

It is simplified—events are not truly independent—but it forces the report to distinguish candidate recall, selection quality, and evidence use.

For a single-path tree of depth $L$, sequential errors may accumulate as

$$
P(\text{correct path})=\prod_{\ell=1}^{L}p_\ell.
$$

Beam search, backtracking, and hybrid routing trade extra compute for recovery.

---

## 11. Assessment

| Component | Weight |
|---|---:|
| Theory notes and derivations | 10% |
| Laboratories | 20% |
| Paper critiques and replications | 10% |
| Projects 1–3 | 18% |
| Projects 4–6 | 18% |
| Capstone proposal and design review | 4% |
| Capstone artifact, report, and defense | 20% |

### Grading priorities

1. correctness and reproducibility;
2. quality of baselines and controls;
3. clarity of the claim;
4. component-level diagnosis;
5. depth of failure analysis;
6. systems measurement;
7. communication and visual evidence;
8. novelty.

Novelty cannot compensate for a weak experiment. A careful negative result can earn full credit.

---

## 12. Recommended compute and engineering policy

The course should remain feasible without a large cluster.

### Minimum tier

- one consumer GPU or limited cloud credits;
- pretrained encoders with cached corpus features;
- exact search on small subsets before ANN;
- short videos and sampled audio during development;
- small rerankers or API models used only for controlled comparisons.

### Extended tier

- parameter-efficient adaptation of multimodal encoders;
- larger video/audio corpora;
- distributed embedding extraction;
- index sharding and online load tests.

### Reproducibility rules

- version data, labels, preprocessing, model weights, and index configuration;
- record random seeds and deterministic limitations;
- cache immutable intermediate features with hashes;
- keep evaluation code independent from model code;
- attach cost, hardware, and elapsed time to every main table;
- save top-k lists so metric changes do not require re-running models;
- never tune on the final test set;
- disclose excluded queries and failed runs.

---

## 13. Reading map

The list is a route through ideas, not a demand to read every paper end to end. Prefer original papers and critical reproduction over summaries.

### Foundations

- Manning, Raghavan, and Schütze, [*Introduction to Information Retrieval*](https://nlp.stanford.edu/IR-book/).
- Büttcher, Clarke, and Cormack, *Information Retrieval: Implementing and Evaluating Search Engines*.
- Liu, *Learning to Rank for Information Retrieval*.
- Karpukhin et al., [Dense Passage Retrieval](https://arxiv.org/abs/2004.04906).
- Khattab and Zaharia, [ColBERT](https://arxiv.org/abs/2004.12832).
- Lewis et al., [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401).
- Malkov and Yashunin, [HNSW](https://arxiv.org/abs/1603.09320).
- Johnson, Douze, and Jégou, [Billion-Scale Similarity Search with GPUs](https://arxiv.org/abs/1702.08734).

### Image and vision–language retrieval

- Sivic and Zisserman, *Video Google: A Text Retrieval Approach to Object Matching in Videos*.
- Jégou et al., *Aggregating Local Descriptors into a Compact Image Representation* (VLAD).
- Radenović, Tolias, and Chum, [Fine-Tuning CNN Image Retrieval with No Human Annotation](https://arxiv.org/abs/1711.02512).
- Radford et al., [Learning Transferable Visual Models From Natural Language Supervision (CLIP)](https://arxiv.org/abs/2103.00020).
- Zhai et al., [Sigmoid Loss for Language Image Pre-Training (SigLIP)](https://arxiv.org/abs/2303.15343).
- Li et al., [BLIP-2](https://arxiv.org/abs/2301.12597), as a bridge from frozen perceptual encoders to language models.

### Video retrieval and grounding

- Zhang et al., [Temporal Sentence Grounding in Videos: A Survey](https://arxiv.org/abs/2201.08071).
- Bain et al., [Frozen in Time](https://arxiv.org/abs/2104.00650).
- Xu et al., [VideoCLIP](https://arxiv.org/abs/2109.14084).
- Grauman et al., [Ego4D](https://arxiv.org/abs/2110.07058).
- Soldan et al., [MAD: A Scalable Dataset for Language Grounding in Videos](https://arxiv.org/abs/2112.00431).

### Audio and audio–visual retrieval

- Hershey et al., [CNN Architectures for Large-Scale Audio Classification](https://arxiv.org/abs/1609.09430).
- Gemmeke et al., [Audio Set](https://research.google/pubs/audio-set-an-ontology-and-human-labeled-dataset-for-audio-events/).
- Elizalde et al., [CLAP: Learning Audio Concepts From Natural Language Supervision](https://arxiv.org/abs/2206.04769).
- Guzhov et al., [AudioCLIP](https://arxiv.org/abs/2106.13043).
- Arandjelović and Zisserman, [Look, Listen and Learn](https://arxiv.org/abs/1705.08168).
- Akbari et al., [VATT: Transformers for Multimodal Self-Supervised Learning](https://arxiv.org/abs/2104.11178).

### Multimodal RAG, structure, and evaluation

- Zhao et al., [Retrieving Multimodal Information for Augmented Generation: A Survey](https://arxiv.org/abs/2303.10868).
- Abootorabi et al., [Ask in Any Modality: A Survey on Multimodal RAG](https://arxiv.org/abs/2502.08826).
- Chen et al., [MuRAG: Multimodal Retrieval-Augmented Generator](https://arxiv.org/abs/2210.02928).
- Sarthi et al., [RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval](https://arxiv.org/abs/2401.18059).
- VectifyAI, [PageIndex open repository](https://github.com/VectifyAI/PageIndex) — an implementation case study, with claims to be independently tested.
- Zhong et al., [VecTree-RAG](https://arxiv.org/abs/2607.23006) — a recent hybrid vector/tree research direction; treat results as provisional until reproduced.

### Safety and faithfulness

- Thakur et al., [BEIR](https://arxiv.org/abs/2104.08663) for heterogeneous retrieval evaluation.
- Greshake et al., [Indirect Prompt Injection Threats](https://arxiv.org/abs/2302.12173).
- Ji et al., [Survey of Hallucination in Natural Language Generation](https://arxiv.org/abs/2202.03629), used critically because multimodal grounding adds different failure channels.

---

## 14. A recommended path through the course

Do not wait until week 17 to build a “RAG app.” Build the evaluator first, then progressively increase the complexity of the evidence.

```mermaid
flowchart TD
    A["Metrics and judgments"] --> B["BM25 and exact dense retrieval"]
    B --> C["Reranking and ANN"]
    C --> D["Image and region retrieval"]
    D --> E["Video moments and long-video hierarchy"]
    E --> F["Audio and audio-visual alignment"]
    F --> G["Multimodal evidence construction"]
    G --> H["Generation and verification"]
    H --> I["Vector vs hybrid vs structured retrieval"]
    I --> J["Capstone: external perceptual memory"]
```

At every arrow, preserve the earlier baseline. The final capstone should still be able to run BM25, exact dense retrieval, and oracle evidence. Otherwise, an impressive end-to-end result may remain scientifically uninterpretable.

---

## 15. Final perspective

The mature view is not “vector RAG versus vectorless RAG,” nor “text versus multimodal.” Each mechanism exposes a different inductive bias:

- lexical indexes preserve exact symbolic overlap;
- dense embeddings supply semantic generalization and efficient candidate search;
- local and multi-vector representations preserve fine-grained perceptual evidence;
- rerankers model richer query–item interactions;
- trees and graphs preserve structure and support explicit navigation;
- generators synthesize evidence but introduce a new source of error;
- verification constrains claims but is itself an imperfect model.

The strongest research asks where each bias helps, where it fails, and how a system can detect the difference before the user pays the cost.

