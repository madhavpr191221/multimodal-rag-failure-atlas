from __future__ import annotations

import importlib
import json
import hashlib
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from multimodal_rag_failure_atlas.experiment import ImageSearch

IndexFamily = Literal['flat', 'ivf-flat', 'pq', 'opq', 'ivf-pq']
BackendPreference = Literal['auto', 'cpu', 'gpu']


@dataclass(frozen=True, slots=True)
class Phase2AIndexSpec:
    index_family: IndexFamily = 'flat'
    backend: BackendPreference = 'auto'
    output_root: Path = Path('outputs/phase2a')
    sample_size: int = 0
    seed: int = 17
    nlist: int = 4096
    m: int = 32
    nbits: int = 8
    opq_dim: int | None = None
    nprobe: int = 32
    training_sample_size: int | None = None


@dataclass(frozen=True, slots=True)
class Phase2ABuildResult:
    spec: Phase2AIndexSpec
    bundle_dir: Path
    index_path: Path
    manifest_path: Path
    items_path: Path
    embeddings_path: Path
    metrics_path: Path
    backend: str
    device_ids: list[int]
    image_count: int
    embedding_dim: int
    build_time_seconds: float
    index_size_bytes: int
    manifest: dict[str, Any]
    metrics: dict[str, Any]

    def summary(self) -> dict[str, Any]:
        return {
            'bundle_dir': str(self.bundle_dir),
            'index_family': self.spec.index_family,
            'backend': self.backend,
            'device_ids': self.device_ids,
            'image_count': self.image_count,
            'embedding_dim': self.embedding_dim,
            'build_time_seconds': self.build_time_seconds,
            'index_size_bytes': self.index_size_bytes,
            'index_path': str(self.index_path),
            'manifest_path': str(self.manifest_path),
            'items_path': str(self.items_path),
            'embeddings_path': str(self.embeddings_path),
            'metrics_path': str(self.metrics_path),
        }


@dataclass(frozen=True, slots=True)
class LoadedIndexBundle:
    bundle_dir: Path
    index: Any
    items: pd.DataFrame
    manifest: dict[str, Any]
    metrics: dict[str, Any]


def _import_faiss(faiss_module: Any | None = None) -> Any:
    if faiss_module is not None:
        return faiss_module
    try:
        return importlib.import_module('faiss')
    except ModuleNotFoundError as error:  # pragma: no cover - environment dependent
        raise RuntimeError(
            'FAISS is required for Phase 2A. Install faiss on this machine, then rerun the index build.'
        ) from error


def _slugify(text: str) -> str:
    slug = text.strip().lower().replace('/', '-')
    for character in (' ', '_', ':'):
        slug = slug.replace(character, '-')
    while '--' in slug:
        slug = slug.replace('--', '-')
    return slug.strip('-') or 'unknown'


def _dataset_split(annotations_path: Path) -> str:
    stem = annotations_path.stem
    if stem.startswith('captions_'):
        return stem.removeprefix('captions_')
    return stem


def _tensor_to_numpy(vectors: object) -> np.ndarray:
    if isinstance(vectors, np.ndarray):
        return np.asarray(vectors, dtype=np.float32)
    detach = getattr(vectors, 'detach', None)
    cpu = getattr(vectors, 'cpu', None)
    if callable(detach) and callable(cpu):
        return cpu().detach().numpy().astype(np.float32, copy=False)
    if hasattr(vectors, '__array__'):
        return np.asarray(vectors, dtype=np.float32)
    raise TypeError('image vectors must be a NumPy array or tensor-like object')


def _file_checksum(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as file_handle:
        for chunk in iter(lambda: file_handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _hash_bytes(values: np.ndarray) -> str:
    return hashlib.sha256(values.tobytes()).hexdigest()


def _current_git_commit() -> str | None:
    if commit := os.environ.get('GIT_COMMIT'):
        return commit
    try:
        completed = subprocess.run(
            ['git', 'rev-parse', 'HEAD'],
            check=True,
            capture_output=True,
            text=True,
        )
    except Exception:  # pragma: no cover - environment dependent
        return None
    return completed.stdout.strip() or None


def _select_backend(faiss: Any, preference: BackendPreference) -> tuple[str, list[int], Any | None]:
    gpu_supported = bool(
        hasattr(faiss, 'get_num_gpus')
        and callable(getattr(faiss, 'get_num_gpus'))
        and getattr(faiss, 'get_num_gpus')() > 0
        and hasattr(faiss, 'StandardGpuResources')
        and hasattr(faiss, 'index_cpu_to_gpu')
    )
    if preference == 'cpu' or not gpu_supported:
        return 'cpu', [], None
    resources = faiss.StandardGpuResources()
    return 'gpu', [0], resources


def _index_factory_string(spec: Phase2AIndexSpec, dimension: int) -> str | None:
    if spec.index_family == 'flat':
        return None
    if spec.index_family == 'ivf-flat':
        return f'IVF{spec.nlist},Flat'
    if spec.index_family == 'pq':
        return f'PQ{spec.m}x{spec.nbits}'
    if spec.index_family == 'opq':
        opq_dim = spec.opq_dim or dimension
        return f'OPQ{spec.m}_{opq_dim},PQ{spec.m}x{spec.nbits}'
    if spec.index_family == 'ivf-pq':
        return f'IVF{spec.nlist},PQ{spec.m}x{spec.nbits}'
    raise ValueError(f'unknown index family: {spec.index_family}')


def _build_cpu_index(faiss: Any, spec: Phase2AIndexSpec, dimension: int) -> Any:
    if spec.index_family == 'flat':
        return faiss.IndexFlatIP(dimension)

    factory_string = _index_factory_string(spec, dimension)
    if factory_string is None:
        raise ValueError('factory string missing for index family')
    metric = getattr(faiss, 'METRIC_INNER_PRODUCT', None)
    if metric is None:
        return faiss.index_factory(dimension, factory_string)
    return faiss.index_factory(dimension, factory_string, metric)


def _maybe_set_nprobe(index: Any, spec: Phase2AIndexSpec) -> None:
    if hasattr(index, 'nprobe'):
        try:
            index.nprobe = spec.nprobe
        except Exception:
            pass
    if hasattr(index, 'quantizer') and hasattr(index.quantizer, 'nprobe'):
        try:
            index.quantizer.nprobe = spec.nprobe
        except Exception:
            pass


def _training_vectors(vectors: np.ndarray, spec: Phase2AIndexSpec) -> np.ndarray:
    if spec.index_family == 'flat':
        return vectors[:0]
    if spec.training_sample_size is None:
        training_count = len(vectors)
    else:
        training_count = min(len(vectors), spec.training_sample_size)
    if training_count <= 0:
        training_count = len(vectors)
    return vectors[:training_count]


def _build_index_with_backend(
    faiss: Any,
    spec: Phase2AIndexSpec,
    vectors: np.ndarray,
    *,
    backend: str,
    device_ids: list[int],
) -> tuple[Any, Any, list[int], dict[str, float]]:
    dimension = vectors.shape[1]
    cpu_index = _build_cpu_index(faiss, spec, dimension)
    train_vectors = _training_vectors(vectors, spec)
    training_start = time.perf_counter()
    if getattr(cpu_index, 'is_trained', True) is False:
        cpu_index.train(train_vectors)
    training_time_seconds = time.perf_counter() - training_start
    _maybe_set_nprobe(cpu_index, spec)

    index_for_add = cpu_index
    gpu_resources = None
    backend_setup_start = time.perf_counter()
    if backend == 'gpu':
        gpu_resources = faiss.StandardGpuResources()
        index_for_add = faiss.index_cpu_to_gpu(gpu_resources, device_ids[0], cpu_index)
        _maybe_set_nprobe(index_for_add, spec)
    backend_setup_time_seconds = time.perf_counter() - backend_setup_start

    add_start = time.perf_counter()
    index_for_add.add(vectors)
    add_time_seconds = time.perf_counter() - add_start

    backend_finalize_start = time.perf_counter()
    if backend == 'gpu':
        cpu_index = faiss.index_gpu_to_cpu(index_for_add)
        _maybe_set_nprobe(cpu_index, spec)
    backend_finalize_time_seconds = time.perf_counter() - backend_finalize_start
    timings = {
        'training_time_seconds': training_time_seconds,
        'backend_setup_time_seconds': backend_setup_time_seconds,
        'add_time_seconds': add_time_seconds,
        'backend_finalize_time_seconds': backend_finalize_time_seconds,
    }
    return cpu_index, index_for_add, device_ids, timings


def _build_items_table(engine: ImageSearch, *, dataset_name: str, dataset_split: str) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for row_index, image in enumerate(engine.images):
        image_id = int(image['id'])
        captions = list(engine.captions_by_image_id.get(image_id, []))
        path = Path(str(image['path']))
        width = image.get('width')
        height = image.get('height')
        aspect_ratio = None
        if width and height:
            aspect_ratio = float(width) / float(height)
        rows.append(
            {
                'row_index': row_index,
                'image_id': image_id,
                'file_name': str(image['file_name']),
                'path': str(path),
                'dataset': dataset_name,
                'split': dataset_split,
                'width': width,
                'height': height,
                'aspect_ratio': aspect_ratio,
                'captions': captions,
                'caption_count': len(captions),
                'tags': [],
                'objects': [],
                'attributes': [],
                'scene_category': None,
                'ocr_text': None,
                'source': 'coco',
                'license': None,
                'checksum': _file_checksum(path),
            }
        )
    return pd.DataFrame(rows)


def build_phase2a_index_bundle(
    engine: ImageSearch,
    spec: Phase2AIndexSpec,
    *,
    faiss_module: Any | None = None,
    git_commit: str | None = None,
) -> Phase2ABuildResult:
    faiss = _import_faiss(faiss_module)
    vectors = _tensor_to_numpy(engine.image_vectors)
    if vectors.ndim != 2:
        raise ValueError('engine image vectors must be a 2D matrix')
    if vectors.shape[0] != len(engine.images):
        raise ValueError('vector count must match image count')

    dataset_name = 'coco'
    dataset_split = _dataset_split(Path(engine.annotations_path))
    actual_sample_size = len(engine.images)
    sample_label = 'all' if actual_sample_size == 0 else f's{actual_sample_size}'
    model_label = _slugify(engine.model_name)
    index_label = f'coco-index-{spec.index_family}'
    backend, device_ids, _ = _select_backend(faiss, spec.backend)
    output_root = Path(spec.output_root)
    bundle_dir = output_root / f'{dataset_name}-{sample_label}' / model_label / backend / index_label
    bundle_dir.mkdir(parents=True, exist_ok=True)

    items_table = _build_items_table(engine, dataset_name=dataset_name, dataset_split=dataset_split)
    items_path = bundle_dir / 'items.parquet'
    items_table.to_parquet(items_path, index=False)

    embeddings_path = bundle_dir / 'embeddings.npy'
    np.save(embeddings_path, vectors.astype(np.float32, copy=False))

    start_time = time.perf_counter()
    cpu_index, _, device_ids, stage_timings = _build_index_with_backend(
        faiss,
        spec,
        vectors,
        backend=backend,
        device_ids=device_ids,
    )
    build_time_seconds = time.perf_counter() - start_time

    index_path = bundle_dir / 'index.faiss'
    serialization_start = time.perf_counter()
    faiss.write_index(cpu_index, str(index_path))
    serialization_time_seconds = time.perf_counter() - serialization_start
    index_size_bytes = index_path.stat().st_size
    total_build_time_seconds = build_time_seconds + serialization_time_seconds

    manifest = {
        'artifact_version': 'phase2a-v1',
        'dataset_name': dataset_name,
        'dataset_split': dataset_split,
        'sample_size': actual_sample_size,
        'image_count': len(engine.images),
        'image_ids': [int(image['id']) for image in engine.images],
        'file_names': [str(image['file_name']) for image in engine.images],
        'source_manifest': str(engine.annotations_path),
        'created_at': datetime.now(timezone.utc).isoformat(),
        'git_commit': git_commit or _current_git_commit(),
        'embedding_model': engine.model_name,
        'embedding_dim': int(vectors.shape[1]),
        'preprocess_version': 'clip-vit-base-patch32-default',
        'normalization': 'l2',
        'vector_dtype': str(vectors.dtype),
        'vector_count': int(vectors.shape[0]),
        'embedding_checksum': _hash_bytes(vectors.astype(np.float32, copy=False)),
        'corpus_checksum': hashlib.sha256(
            ''.join(items_table['checksum'].astype(str).tolist()).encode('utf-8')
        ).hexdigest(),
        'index_family': spec.index_family,
        'metric': 'inner_product',
        'backend': backend,
        'device_ids': device_ids,
        'faiss_version': getattr(faiss, '__version__', None),
        'nlist': spec.nlist,
        'nprobe': spec.nprobe,
        'm': spec.m,
        'nbits': spec.nbits,
        'opq_dim': spec.opq_dim or vectors.shape[1],
        'training_sample_size': len(_training_vectors(vectors, spec)),
        'rerank_enabled': False,
        'rerank_model': None,
        'build_seed': spec.seed,
        'build_time_seconds': build_time_seconds,
        'serialization_time_seconds': serialization_time_seconds,
        'total_build_time_seconds': total_build_time_seconds,
        **stage_timings,
        'index_size_bytes': index_size_bytes,
        'peak_memory_bytes': None,
        'top_k': None,
        'query_set_version': None,
        'query_count': None,
        'distance_metric': 'cosine',
        'search_time_ms': None,
        'query_batch_size': None,
        'metadata_columns': list(items_table.columns),
        'hybrid_metadata_fields': [
            'captions',
            'caption_count',
            'tags',
            'objects',
            'attributes',
            'scene_category',
            'ocr_text',
            'source',
            'license',
            'width',
            'height',
            'aspect_ratio',
            'checksum',
        ],
    }

    metrics = {
        'bundle': f'{dataset_name}-{sample_label}/{model_label}/{backend}/{index_label}',
        'index_family': spec.index_family,
        'backend': backend,
        'device_ids': device_ids,
        'image_count': len(engine.images),
        'vector_count': int(vectors.shape[0]),
        'embedding_dim': int(vectors.shape[1]),
        'build_time_seconds': build_time_seconds,
        'serialization_time_seconds': serialization_time_seconds,
        'total_build_time_seconds': total_build_time_seconds,
        **stage_timings,
        'index_size_bytes': index_size_bytes,
        'sample_size': actual_sample_size,
        'dataset_split': dataset_split,
        'recall_at_1': None,
        'recall_at_5': None,
        'recall_at_10': None,
        'mrr': None,
        'ndcg': None,
        'reconstruction_error': None,
        'reranking_gain': None,
        'latency_ms': None,
        'memory_bytes': None,
    }

    manifest_path = bundle_dir / 'manifest.json'
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    metrics_path = bundle_dir / 'metrics.json'
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding='utf-8')

    return Phase2ABuildResult(
        spec=spec,
        bundle_dir=bundle_dir,
        index_path=index_path,
        manifest_path=manifest_path,
        items_path=items_path,
        embeddings_path=embeddings_path,
        metrics_path=metrics_path,
        backend=backend,
        device_ids=device_ids,
        image_count=len(engine.images),
        embedding_dim=int(vectors.shape[1]),
        build_time_seconds=build_time_seconds,
        index_size_bytes=index_size_bytes,
        manifest=manifest,
        metrics=metrics,
    )


def build_phase2a_index_suite(
    engine: ImageSearch,
    specs: list[Phase2AIndexSpec],
    *,
    faiss_module: Any | None = None,
    git_commit: str | None = None,
    max_workers: int = 1,
) -> list[Phase2ABuildResult]:
    if max_workers <= 0:
        raise ValueError('max_workers must be positive')
    faiss = _import_faiss(faiss_module)
    uses_gpu = any(_select_backend(faiss, spec.backend)[0] == 'gpu' for spec in specs)
    worker_count = 1 if uses_gpu else min(max_workers, len(specs))
    if worker_count == 1:
        return [
            build_phase2a_index_bundle(
                engine,
                spec,
                faiss_module=faiss,
                git_commit=git_commit,
            )
            for spec in specs
        ]

    ordered_results: list[Phase2ABuildResult | None] = [None] * len(specs)
    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        futures = {
            executor.submit(
                build_phase2a_index_bundle,
                engine,
                spec,
                faiss_module=faiss,
                git_commit=git_commit,
            ): index
            for index, spec in enumerate(specs)
        }
        for future in as_completed(futures):
            ordered_results[futures[future]] = future.result()
    return [result for result in ordered_results if result is not None]



def load_index_bundle(
    bundle_dir: str | Path,
    *,
    faiss_module: Any | None = None,
) -> LoadedIndexBundle:
    faiss = _import_faiss(faiss_module)
    bundle_dir = Path(bundle_dir)
    index = faiss.read_index(str(bundle_dir / 'index.faiss'))
    manifest = json.loads((bundle_dir / 'manifest.json').read_text(encoding='utf-8'))
    metrics = json.loads((bundle_dir / 'metrics.json').read_text(encoding='utf-8'))
    items = pd.read_parquet(bundle_dir / 'items.parquet').sort_values('row_index')
    _maybe_set_nprobe(
        index,
        Phase2AIndexSpec(
            index_family=manifest['index_family'],
            nprobe=int(manifest.get('nprobe') or 32),
        ),
    )
    return LoadedIndexBundle(
        bundle_dir=bundle_dir,
        index=index,
        items=items,
        manifest=manifest,
        metrics=metrics,
    )


def search_index_bundle(
    bundle: LoadedIndexBundle,
    query_vector: object,
    *,
    top_k: int = 5,
) -> list[dict[str, object]]:
    if top_k <= 0:
        raise ValueError('top_k must be positive')
    vector = _tensor_to_numpy(query_vector)
    if vector.ndim == 1:
        vector = vector.reshape(1, -1)
    if vector.shape[0] != 1:
        raise ValueError('query_vector must contain exactly one vector')

    scores, row_indices = bundle.index.search(
        vector.astype(np.float32, copy=False),
        min(top_k, len(bundle.items)),
    )
    results: list[dict[str, object]] = []
    for score, row_index in zip(scores[0], row_indices[0], strict=True):
        if int(row_index) < 0:
            continue
        item = bundle.items.iloc[int(row_index)]
        captions = [str(caption) for caption in item['captions']]
        results.append(
            {
                'image_id': int(item['image_id']),
                'file_name': str(item['file_name']),
                'path': str(item['path']),
                'captions': captions,
                'primary_caption': captions[0] if captions else None,
                'score': float(score),
            }
        )
    return results