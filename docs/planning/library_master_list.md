# Library Master List

## 1. Purpose

This document records the planned software dependencies for the Multimodal RAG Failure Atlas. It is a dependency decision register, not an instruction to install every package immediately.

Libraries are introduced only when a research phase requires them. This keeps the environment auditable, reduces accidental coupling, and prevents framework choices from determining the experimental design.

## 2. Runtime Decision

### Recommended Python version

Use **Python 3.12** for the initial research environment.

The repository currently declares Python 3.14, but the broader Windows scientific and PyTorch ecosystem should be validated before adopting that version. Python 3.12 is the conservative choice for PyTorch, vision, video, and native-extension compatibility.

### Package and environment manager

Use **uv** for:

- Python version selection;
- virtual environment creation;
- dependency groups;
- deterministic lockfile generation;
- reproducible command execution.

No dependency should be added without:

- a phase requirement;
- an identified owner or use site;
- a compatibility check on Windows;
- a documented reason it is preferred over the standard library or an existing dependency.

## 3. Dependency Status Vocabulary

| Status | Meaning |
|---|---|
| Required | Needed to satisfy the phase acceptance criteria |
| Recommended | Strong default, but replaceable without changing the research question |
| Optional | Added only for a declared experiment or comparison |
| Deferred | Intentionally excluded until a later phase |
| Avoid | Conflicts with scope, transparency, or reproducibility goals |

## 4. Core Scientific Stack

| Package | Status | First phase | Responsibility |
|---|---|---|---|
| torch | Required | Phase 1 | Tensor computation, GPU inference, embeddings, normalization |
| torchvision | Required | Phase 1 | Canonical image preprocessing and controlled image transforms |
| transformers | Required | Phase 1 | CLIP or SigLIP encoders and later vision-language generators |
| accelerate | Recommended | Phase 1 | Device placement and inference utilities |
| pillow | Required | Phase 1 | Image loading and simple deterministic transforms |
| numpy | Required | Phase 1 | Vector arrays and numerical operations |
| pandas | Required | Phase 1 | Manifests, per-query records, and tabular analysis |
| pyarrow | Required | Phase 1 | Parquet persistence for experiment records |
| scipy | Required | Phase 1 | Bootstrap intervals and statistical analysis |
| scikit-learn | Required | Phase 1 | PCA, calibration, clustering, and independent metric checks |
| matplotlib | Required | Phase 1 | Publication-style figures |
| seaborn | Recommended | Phase 1 | Statistical visualization |
| tqdm | Recommended | Phase 1 | Experiment progress reporting |
| pydantic | Recommended | Phase 1 | Validated manifest and configuration schemas |
| pyyaml | Recommended | Phase 1 | Human-readable experiment configuration |

## 5. Model Interface Decision

### Initial choice

Use **transformers** as the initial model interface.

It provides one interface family for:

- CLIP image and text encoders;
- SigLIP-family encoders;
- canonical processors;
- future local vision-language generators.

### Optional comparison library

Add **open-clip-torch** only when the research question explicitly compares pretrained CLIP-family checkpoints unavailable through the initial interface.

Do not begin with both libraries. Two model ecosystems create duplicate preprocessing, checkpoint, tokenizer, and normalization conventions that must otherwise be reconciled before the first baseline.

### Avoid

Do not make the legacy package named **clip** the default dependency. CLIP is primarily the model family used by the study, not a requirement to adopt one particular historical package.

## 6. Image Processing Libraries

| Package | Status | First phase | Responsibility |
|---|---|---|---|
| pillow | Required | Phase 1 | Loading, conversion, resize, and simple perturbations |
| torchvision | Required | Phase 1 | Model-aligned transforms and tensor preprocessing |
| albumentations | Optional | Phase 1 | Broad perturbation catalog when explicitly justified |
| kornia | Optional | Phase 1 | GPU-native or differentiable image operations |
| scikit-image | Optional | Phase 1 | Classical image-quality measurements |
| opencv-python-headless | Deferred | Phase 5 | Video operations, optical flow, motion, and classical imaging |

Pillow and torchvision are sufficient for the initial image study. OpenCV is not a Phase 1 requirement.

If OpenCV is introduced, install only one distribution. Prefer **opencv-python-headless** because the project does not require OpenCV desktop GUI windows. Do not install it alongside **opencv-python**.

## 7. Retrieval and Systems Libraries

| Package | Status | First phase | Responsibility |
|---|---|---|---|
| faiss-cpu | Required | Phase 2 | Exact inner-product and HNSW vector search |
| psutil | Required | Phase 2 | Process memory and hardware measurements |
| pyperf | Recommended | Phase 2 | Controlled latency benchmarking |
| hnswlib | Optional | Phase 2 | Independent HNSW implementation for cross-checks |
| duckdb | Recommended | Phase 3 | Querying large Parquet experiment tables |

FAISS must remain visible in the experiment design. Exact and approximate index construction, normalization, search parameters, timings, and returned scores must not be hidden behind a vector-store wrapper.

For cosine similarity:

1. normalize corpus vectors;
2. normalize query vectors;
3. use inner-product search;
4. treat exact search as the systems oracle;
5. compare HNSW results against that oracle.

### Deferred retrieval products

Do not add Pinecone, Weaviate, Qdrant, Chroma, Milvus, Elasticsearch vector search, or another managed vector database during Phases 1 and 2. These systems solve operational problems that are outside the initial research questions and can hide index configuration details.

## 8. Analysis and Failure-Browser Libraries

| Package | Status | First phase | Responsibility |
|---|---|---|---|
| plotly | Recommended | Phase 3 | Interactive retrieval and geometry figures |
| streamlit | Recommended | Phase 3 | Evidence and failure-analysis browser |
| duckdb | Recommended | Phase 3 | Filtering persisted Parquet records |
| jinja2 | Recommended | Phase 3 | Reproducible static HTML reports |

The canonical metrics and failure records must be computed outside the Streamlit application. The browser reads persisted artifacts and must not silently redefine analysis logic.

SQLite from the Python standard library may be used for annotation workflow state. A separate database server is not required.

## 9. Retrieval-Conditioned Generation Libraries

| Package | Status | First phase | Responsibility |
|---|---|---|---|
| transformers | Required for local models | Phase 4 | Local vision-language generation |
| langchain-core | Optional | Phase 4 | Multimodal message and model abstractions |
| langchain-openai | Optional | Phase 4 | OpenAI provider adapter |
| langchain-anthropic | Optional | Phase 4 | Anthropic provider adapter |
| full langchain | Deferred | Phase 4 | Higher-level chains only when explicitly justified |

### LangChain policy

LangChain is acceptable as a thin generation or provider adapter in Phase 4. It should not own:

- Phase 1 metric definitions;
- embedding persistence;
- Phase 2 FAISS index construction;
- exact-search rankings;
- ANN parameter sweeps;
- canonical experiment provenance.

For one local Hugging Face generator, call Transformers directly. For a study comparing multiple hosted providers, LangChain can normalize multimodal message construction and invocation.

Install only the provider integration actually used. Do not install every LangChain integration preemptively.

### Evaluation frameworks

Do not adopt RAGAS or another text-oriented RAG evaluator as the primary evaluation layer. Phase 4 requires custom paired treatment effects, evidence-grounding rubrics, and human-audited judgments. External evaluation packages may be exploratory comparisons only.

## 10. Video Libraries and External Tools

| Package or tool | Status | First phase | Responsibility |
|---|---|---|---|
| av | Required | Phase 5 | Timestamp-aware video decoding through PyAV |
| opencv-python-headless | Required when motion operations begin | Phase 5 | Optical flow, frame operations, classical vision |
| einops | Recommended | Phase 5 | Clear frame and clip tensor rearrangement |
| FFmpeg executable | Required | Phase 5 | Inspection, probing, normalization, and debugging |
| decord | Optional | Phase 5 | Alternative high-throughput decoding after compatibility review |

PyAV should provide reproducible timestamp-aware decoding. OpenCV should support image-processing and motion experiments. Their responsibilities must remain explicit rather than allowing different experiments to decode frames through undocumented paths.

FFmpeg is an external system dependency, not a Python package. Its version must be captured in run provenance.

## 11. Development and Quality Libraries

| Package | Status | Responsibility |
|---|---|---|
| pytest | Required | Unit and integration testing |
| pytest-cov | Recommended | Test coverage reporting |
| hypothesis | Recommended | Property-based metric and ranking tests |
| ruff | Required | Formatting and linting |
| mypy | Recommended | Static type checking |
| pre-commit | Recommended | Local quality checks |
| jupyter | Recommended | Exploratory analysis |
| ipykernel | Recommended | Project kernel registration |

Notebooks are for exploration, visual inspection, and report development. Canonical experiment runs and metric generation must be reproducible outside notebooks.

## 12. Proposed Dependency Groups

The eventual project configuration should use dependency groups similar to:

| Group | Contents |
|---|---|
| core | PyTorch, Transformers, image, numerical, tabular, statistics |
| retrieval | FAISS and systems-measurement tools |
| analysis | Plotly, DuckDB, Streamlit, Jinja |
| rag | LangChain core and exactly one selected provider adapter |
| video | PyAV, OpenCV headless, einops |
| dev | Tests, linting, typing, notebooks |

These are planning categories. Exact package declarations and versions should be written only after hardware and compatibility validation.

## 13. Phase Installation Sequence

### Before Phase 1 implementation

Install:

- core scientific stack;
- chosen model interface;
- development and quality tools.

Do not install FAISS, LangChain, Streamlit, or video dependencies merely because later phases mention them.

### At Phase 2 entry

Add FAISS and systems-measurement tools after the exact semantic baseline and persisted embeddings exist.

### At Phase 3 entry

Add analysis-browser libraries after the annotation and browser data contracts are written.

### At Phase 4 entry

Select either:

- local Transformers generation; or
- LangChain core plus one provider integration.

Do not select both paths without an explicit model-comparison requirement.

### At Phase 5 entry

Add PyAV, OpenCV headless, einops, and the FFmpeg system dependency after the video dataset and decoding contract are approved.

## 14. Libraries Intentionally Avoided Initially

| Library family | Reason |
|---|---|
| Managed vector databases | Hide or constrain index-level experiments |
| Agent frameworks | Outside the causal retrieval and grounding questions |
| Generic document loaders | Project is image and video centered |
| Text chunking frameworks | Not relevant to the initial evidence unit |
| Multiple experiment config frameworks | Pydantic and YAML are sufficient initially |
| Multiple model hubs or CLIP wrappers | Create preprocessing and revision ambiguity |
| GUI OpenCV package | Desktop windows are not required |
| Multiple video decoders per experiment | Undermines timestamp reproducibility |
| Automated RAG judges as ground truth | Insufficient for claim-level visual grounding |

## 15. Reproducibility Requirements

Every run must record:

- Python version;
- locked dependency versions;
- operating system;
- PyTorch build;
- CUDA and driver information when applicable;
- model identifiers and immutable revisions;
- external FFmpeg version for video;
- exact preprocessing and normalization policy;
- FAISS index family and parameters;
- LangChain and provider adapter versions when used.

Model weights are research artifacts, not ordinary library dependencies. Their identifiers and revisions belong in model cards and run manifests.

## 16. Decisions Required Before Creating the Lockfile

1. Confirm CPU-only or NVIDIA GPU execution.
2. Record GPU model, driver, and supported CUDA runtime if applicable.
3. Change or confirm the Python version.
4. Select the Phase 1 baseline model and model interface.
5. Confirm whether dataset access needs the Hugging Face datasets package.
6. Confirm whether experiment records will use Pandas plus Parquet as planned.
7. Decide whether static reports are sufficient until Phase 3.

## 17. Reference Documentation

- [PyTorch installation](https://docs.pytorch.org/get-started/locally/)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers/)
- [FAISS metric types and cosine similarity](https://github.com/facebookresearch/faiss/wiki/MetricType-and-distances)
- [LangChain multimodal messages](https://docs.langchain.com/oss/python/langchain/messages)
- [PyAV documentation](https://pyav.org/docs/stable/)
- [OpenCV documentation](https://docs.opencv.org/)
