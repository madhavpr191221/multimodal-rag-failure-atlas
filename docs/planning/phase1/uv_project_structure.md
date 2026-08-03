# Phase 1 uv Project Structure

## 1. Purpose

This document proposes the repository layout that will implement the Phase 1 contracts. It is a scaffold design and learning guide, not permission to generate the full codebase automatically.

The layout follows current uv packaged-project conventions:

- an installable project with a build system;
- a `src/` package layout;
- distribution name with hyphens and import package with underscores;
- console entry points declared in `pyproject.toml`;
- development tools in `[dependency-groups]`;
- execution through `uv run`.

The installed local uv version observed during planning is `0.10.10`. Exact `uv_build` version constraints must be selected when the packaging edit is made, not copied from an unrelated project.

## 2. Naming Decisions

| Concept | Name | Reason |
|---|---|---|
| Distribution | `multimodal-rag-failure-atlas` | Existing project identity and PyPI-style naming |
| Import package | `multimodal_rag_failure_atlas` | Python import normalization |
| Console command | `mmra` | Short, memorable command for experiment workflows |
| Source root | `src` | Prevents accidental imports from the repository root |
| Test root | `tests` | Conventional test discovery and clear separation |

Do not rename the import package to a vague name such as `core`, `app`, or `rag`.

## 3. Proposed Repository Tree

```text
multimodal_rag/
├── .gitignore
├── .python-version
├── LICENSE
├── README.md
├── pyproject.toml
├── uv.lock
│
├── configs/
│   └── phase1/
│       ├── clean_coco.yaml
│       ├── sugarcrepe.yaml
│       └── perturbation_pilot.yaml
│
├── src/
│   └── multimodal_rag_failure_atlas/
│       ├── __init__.py
│       ├── cli.py
│       │
│       ├── contracts/
│       │   ├── __init__.py
│       │   ├── common.py
│       │   ├── datasets.py
│       │   ├── embeddings.py
│       │   ├── retrieval.py
│       │   ├── experiments.py
│       │   └── audits.py
│       │
│       ├── data/
│       │   ├── __init__.py
│       │   ├── coco.py
│       │   ├── sugarcrepe.py
│       │   └── validation.py
│       │
│       ├── models/
│       │   ├── __init__.py
│       │   └── clip_encoder.py
│       │
│       ├── retrieval/
│       │   ├── __init__.py
│       │   └── exact.py
│       │
│       ├── evaluation/
│       │   ├── __init__.py
│       │   ├── metrics.py
│       │   └── uncertainty.py
│       │
│       ├── perturbations/
│       │   ├── __init__.py
│       │   ├── image.py
│       │   └── text.py
│       │
│       ├── analysis/
│       │   ├── __init__.py
│       │   ├── geometry.py
│       │   ├── hubness.py
│       │   └── failure_audit.py
│       │
│       └── storage/
│           ├── __init__.py
│           ├── manifests.py
│           ├── tabular.py
│           └── embeddings.py
│
├── tests/
│   ├── fixtures/
│   │   ├── contracts/
│   │   └── tiny_benchmarks/
│   ├── unit/
│   │   ├── contracts/
│   │   ├── data/
│   │   ├── retrieval/
│   │   └── evaluation/
│   └── integration/
│       ├── test_tiny_coco_pipeline.py
│       └── test_embedding_round_trip.py
│
├── artifacts/
│   └── README.md
├── reports/
│   └── phase1/
├── notebooks/
│   └── README.md
└── docs/
    └── planning/
        └── phase1/
```

Generated contents beneath `artifacts/` remain ignored. A tracked `artifacts/README.md` may document local artifact conventions if the ignore rules explicitly permit it.

## 4. Why a `src/` Layout

Without a `src/` layout, running Python from the repository root can accidentally import local files that were never installed. That hides packaging mistakes.

With a `src/` layout:

- imports resolve through the installed editable package;
- tests exercise the package users actually install;
- repository-root files do not become accidental modules;
- package boundaries become explicit.

The current root `main.py` is not part of this structure and remains user-owned and untracked.

## 5. Package Responsibilities

### `contracts`

Defines immutable record shapes, enums, invariants, and schema versions. It contains no dataset parsing, model loading, file I/O, or metric aggregation.

### `data`

Translates raw benchmark formats into canonical contracts and validates source relationships. It knows COCO and SugarCrepe details but knows nothing about CLIP.

### `models`

Owns processor/model loading and ordered image/text encoding. It emits embedding contracts and does not define benchmark relevance.

### `retrieval`

Owns exact similarity and deterministic ranking. It consumes embeddings and task specifications; it does not parse datasets.

### `evaluation`

Computes per-query and aggregate metrics plus uncertainty from rankings and relevance judgments.

### `perturbations`

Creates deterministic derived inputs and pair mappings. It never overwrites canonical clean records.

### `analysis`

Contains geometry, hubness, predictive diagnostics, sampling, and failure-audit transformations over saved evidence.

### `storage`

Serializes and validates manifests, Parquet tables, and embedding artifacts. Storage code does not own scientific definitions.

### `cli.py`

Provides thin command orchestration. It validates arguments, calls package functions, reports artifact locations, and returns meaningful exit codes. Scientific logic must not live in CLI handlers.

## 6. Dependency Direction

The intended dependency flow is:

```text
contracts
   ↑
data     models
   ↑       ↑
storage  retrieval
      \    /
      evaluation
          ↑
 perturbations  analysis
          \      /
             cli
```

Practical rules:

- Every domain package may import `contracts`.
- `contracts` imports only the Python standard library unless an ADR approves otherwise.
- `data` must not import `models`, `retrieval`, `evaluation`, or `analysis`.
- `models` must not import benchmark adapters.
- `retrieval` must not import Transformers or raw dataset parsers.
- `evaluation` may consume retrieval contracts but must not rerun the encoder.
- `analysis` consumes durable evidence rather than hidden in-memory state.
- `cli` may compose layers but must not become a second implementation layer.

## 7. Configuration Policy

YAML configuration files describe experiment choices, not Python objects.

Tracked configurations should contain:

- dataset logical roots and snapshot expectations;
- model identifier and requested revision;
- task direction and retrieval cutoffs;
- batch, device, and dtype preferences;
- perturbation family and severity;
- metric and uncertainty settings;
- output artifact root.

Configurations must not contain secrets, machine-specific absolute paths, timestamps, generated run IDs, or derived metric values.

Runtime precedence should be explicit:

1. package defaults for safe universal behavior;
2. tracked experiment configuration;
3. explicit CLI overrides;
4. no hidden environment-variable overrides except environment concerns such as cache locations.

## 8. Planned `pyproject.toml` Changes

The current file already defines the project, Python range, scientific dependencies, CPU/CUDA extras, conflicts, and PyTorch indexes. Do not replace it with a newly generated file.

Add these concepts deliberately:

```toml
[project.scripts]
mmra = 'multimodal_rag_failure_atlas.cli:main'

[build-system]
requires = ['uv_build>=0.10.10,<0.11.0']
build-backend = 'uv_build'

[tool.uv.build-backend]
module-name = 'multimodal_rag_failure_atlas'
module-root = 'src'

[dependency-groups]
dev = [
    'pytest',
    'pytest-cov',
    'ruff',
]
```

The `uv_build` range matches the locally installed uv generation. Confirm it when applying the edit or deliberately update uv first. Do not copy a range from another repository merely because it looks newer.

The `dev` group is local tooling and is not published as a runtime requirement. uv syncs the special `dev` group by default unless configured otherwise.

## 9. Dependency Policy

- Keep normal Phase 1 libraries in `[project].dependencies`.
- Keep PyTorch and TorchVision in mutually exclusive `cpu` and `cu130` extras; the existing configuration follows the official uv PyTorch pattern.
- Keep test, coverage, lint, formatting, and type tools in `[dependency-groups].dev`.
- Do not add LangChain, FAISS, OpenCV, Streamlit, Gradio, or Pydantic yet. None is required by the first implementation slice.

## 10. CLI Shape

The eventual `mmra` command should expose research operations rather than one monolithic pipeline:

```text
mmra data audit-coco
mmra data audit-sugarcrepe
mmra encode images
mmra encode captions
mmra retrieve exact
mmra evaluate coco
mmra evaluate sugarcrepe
mmra perturb pilot
mmra analyze geometry
mmra analyze failures
mmra report phase1
```

These names are provisional. Add only the command currently being implemented. A CLI handler parses and validates arguments, calls one package workflow, reports artifacts, and returns a meaningful exit code. Scientific logic does not live in CLI handlers.

## 11. Test Structure

Unit tests run without model downloads or full datasets. They cover contracts, IDs, foreign keys, rankings, ties, metrics, fingerprints, and serialization.

The first integration path uses deterministic fake embeddings:

```text
tiny records → fake embeddings → exact ranking → query evidence → metrics
```

This isolates retrieval correctness from CLIP behavior. A later marked integration test may use a tiny real CLIP fixture without making ordinary unit tests require network access or a GPU.

Tests should describe behavior, for example:

- `test_caption_must_reference_known_image`
- `test_tied_scores_use_candidate_id_order`
- `test_aggregate_recall_reconstructs_from_queries`
- `test_embedding_rows_follow_manifest_order`
- `test_identity_perturbation_preserves_fingerprint`

## 12. Scripts and Notebooks

Do not create `scripts/` initially. Package workflows should use `mmra` or imported functions. Any future script remains a thin wrapper.

Notebooks are for exploration and visual inspection. They consume saved artifacts and cannot be the only place where a metric, perturbation, or figure is produced.

## 13. Artifact Layout

```text
artifacts/
└── phase1/
    └── <run-id>/
        ├── run.yaml
        ├── inputs/
        ├── embeddings/
        ├── rankings/
        ├── metrics/
        ├── audits/
        └── figures/
```

Input entries usually reference fingerprints and manifests rather than copying raw images. Tracked report assets identify their source run.

## 14. Manual Scaffolding Sequence

Create the structure in learning checkpoints rather than all at once.

### S1 — Package identity

Manually add the build-system, backend, and console-script tables. Create only:

```text
src/multimodal_rag_failure_atlas/__init__.py
src/multimodal_rag_failure_atlas/cli.py
tests/unit/
```

Then verify:

```powershell
uv sync --extra cu130
uv run mmra --help
uv run python -c 'import multimodal_rag_failure_atlas'
```

### S2 — Contract core

Create `contracts/common.py` and `contracts/datasets.py` with only the records required for the tiny fixture. Add valid and invalid unit tests.

### S3 — Dataset boundary

Create the COCO adapter and validator. Begin with two images and three captions, not all 5,000 images.

### S4 — Retrieval oracle

Add retrieval contracts, fake embeddings, exact ranking, and hand-computable metrics. Do not load CLIP yet.

### S5 — Storage round trip

Persist and reload tiny manifests and per-query evidence. Verify fingerprints and row alignment.

### S6 — Real encoder smoke test

Only after S1 through S5 pass, add frozen CLIP and test a tiny local batch.

### S7 — Full manifests

Run complete COCO and SugarCrepe audits. Review counts and exclusions before full embedding extraction.

## 15. What Not to Scaffold Yet

The tree shows the intended destination, but do not create empty modules just to match it.

Wait to create perturbations until the clean baseline, geometry until rankings are trustworthy, reporting until evidence is stable, and all Phase 2 ANN or RAG packages until their phases begin.

## 16. First Implementation Slice

The first educational slice contains only:

1. package installation;
2. common ID and fingerprint contracts;
3. image and caption contracts;
4. exclusion contracts;
5. tiny hand-written fixtures;
6. validation tests.

It contains no CLIP, COCO parser, retrieval, metrics, or CUDA logic. This narrow slice lets each design choice be understood before another layer is introduced.

## 17. Structure Definition of Done

- The project installs through uv.
- Imports resolve through the installed `src/` package.
- Distribution, module, and CLI names are explicit.
- Development tools are separate from runtime dependencies.
- Domain boundaries mirror the contract document.
- Tests mirror behavior and dependencies.
- Scripts and notebooks cannot become hidden production paths.
- Generated artifacts are isolated from tracked research outputs.
- Only modules needed by the current checkpoint exist.

## 18. Recommended Next Session

Review the contract names and tree together. Then implement only S1 manually, explaining each `pyproject.toml` field before entering it. Stop when package import and `mmra --help` work; do not continue into retrieval.
