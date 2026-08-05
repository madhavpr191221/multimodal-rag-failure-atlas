from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from multimodal_rag_failure_atlas.experiment import load_coco_sample
from multimodal_rag_failure_atlas.indexing.faiss_bundles import (
    Phase2AIndexSpec,
    build_phase2a_index_bundle,
    build_phase2a_index_suite,
    load_index_bundle,
    search_index_bundle,
)


class FakeIndex:
    def __init__(self, name: str, *, trained: bool = False) -> None:
        self.name = name
        self.is_trained = trained
        self.nprobe = None
        self.quantizer = SimpleNamespace(nprobe=None)
        self.add_shape = None
        self.trained_shape = None
        self.ntotal = 0

    def train(self, vectors) -> None:
        self.is_trained = True
        self.trained_shape = tuple(vectors.shape)

    def add(self, vectors) -> None:
        self.add_shape = tuple(vectors.shape)
        self.ntotal = int(vectors.shape[0])


class FakeGpuIndex:
    def __init__(self, cpu_index: FakeIndex) -> None:
        self.cpu_index = cpu_index
        self.is_trained = cpu_index.is_trained
        self.nprobe = cpu_index.nprobe
        self.quantizer = cpu_index.quantizer

    def add(self, vectors) -> None:
        self.cpu_index.add(vectors)


class FakeFaissModule:
    METRIC_INNER_PRODUCT = 1
    __version__ = 'fake-faiss'

    def __init__(self, gpu_count: int) -> None:
        self._gpu_count = gpu_count
        self.written_index = None

    def get_num_gpus(self) -> int:
        return self._gpu_count

    class StandardGpuResources:
        pass

    def IndexFlatIP(self, dimension: int) -> FakeIndex:
        return FakeIndex(f'flat-ip-{dimension}', trained=True)

    def index_factory(self, dimension: int, description: str, metric=None) -> FakeIndex:
        return FakeIndex(f'{description}:{dimension}')

    def index_cpu_to_gpu(self, resources, device_id: int, cpu_index: FakeIndex) -> FakeGpuIndex:
        return FakeGpuIndex(cpu_index)

    def index_gpu_to_cpu(self, gpu_index: FakeGpuIndex) -> FakeIndex:
        return gpu_index.cpu_index

    def write_index(self, index: FakeIndex, path: str) -> None:
        Path(path).write_text(index.name, encoding='utf-8')


class FakeEngine:
    def __init__(self, image_paths: list[Path]) -> None:
        self.annotations_path = Path('data/coco/annotations/captions_val2017.json')
        self.model_name = 'openai/clip-vit-base-patch32'
        self.images = []
        self.captions_by_image_id = {}
        vectors = []
        for image_id, image_path in enumerate(image_paths, start=1):
            self.images.append(
                {
                    'id': image_id,
                    'file_name': image_path.name,
                    'path': str(image_path),
                    'width': 2,
                    'height': 2,
                }
            )
            self.captions_by_image_id[image_id] = [f'caption {image_id}']
            vectors.append([float(image_id), float(image_id) + 0.5])
        self.image_vectors = np.asarray(vectors, dtype='float32')


def test_load_coco_sample_all_returns_every_image(tmp_path) -> None:
    annotations_path = tmp_path / 'captions_val2017.json'
    annotations_path.write_text(
        json.dumps(
            {
                'images': [
                    {'id': 1, 'file_name': 'one.jpg', 'width': 2, 'height': 2},
                    {'id': 2, 'file_name': 'two.jpg', 'width': 4, 'height': 2},
                ],
                'annotations': [
                    {'id': 1, 'image_id': 1, 'caption': 'caption one'},
                    {'id': 2, 'image_id': 2, 'caption': 'caption two'},
                ],
            }
        ),
        encoding='utf-8',
    )
    images_dir = tmp_path / 'images'
    images_dir.mkdir()
    for file_name in ('one.jpg', 'two.jpg'):
        Image.new('RGB', (2, 2)).save(images_dir / file_name)

    images, captions = load_coco_sample(annotations_path, images_dir, sample_size=0, seed=17)

    assert [image['file_name'] for image in images] == ['one.jpg', 'two.jpg']
    assert images[0]['width'] == 2
    assert images[1]['height'] == 2
    assert len(captions) == 2


def test_phase2a_bundle_builds_and_records_gpu_backend(tmp_path) -> None:
    image_paths = []
    for file_name in ('one.jpg', 'two.jpg'):
        image_path = tmp_path / file_name
        Image.new('RGB', (2, 2)).save(image_path)
        image_paths.append(image_path)

    engine = FakeEngine(image_paths)
    bundle = build_phase2a_index_bundle(
        engine,
        Phase2AIndexSpec(index_family='flat', backend='auto', output_root=tmp_path / 'outputs'),
        faiss_module=FakeFaissModule(gpu_count=1),
        git_commit='abc123',
    )

    assert bundle.backend == 'gpu'
    assert bundle.device_ids == [0]
    assert bundle.bundle_dir.name == 'coco-index-flat'
    assert bundle.index_path.exists()
    assert bundle.manifest_path.exists()
    assert bundle.items_path.exists()
    assert bundle.embeddings_path.exists()
    assert bundle.metrics_path.exists()
    assert bundle.manifest['git_commit'] == 'abc123'
    assert bundle.manifest['backend'] == 'gpu'
    assert bundle.manifest['image_count'] == 2
    items = pd.read_parquet(bundle.items_path)
    assert list(items['file_name']) == ['one.jpg', 'two.jpg']
    assert bundle.index_path.read_text(encoding='utf-8') == 'flat-ip-2'
    assert bundle.metrics['training_time_seconds'] >= 0
    assert bundle.metrics['add_time_seconds'] >= 0
    assert bundle.metrics['serialization_time_seconds'] >= 0
    assert bundle.metrics['total_build_time_seconds'] >= 0


def test_phase2a_bundle_falls_back_to_cpu_when_gpu_missing(tmp_path) -> None:
    image_paths = []
    for file_name in ('one.jpg', 'two.jpg'):
        image_path = tmp_path / file_name
        Image.new('RGB', (2, 2)).save(image_path)
        image_paths.append(image_path)

    engine = FakeEngine(image_paths)
    bundle = build_phase2a_index_bundle(
        engine,
        Phase2AIndexSpec(index_family='ivf-pq', backend='auto', output_root=tmp_path / 'outputs'),
        faiss_module=FakeFaissModule(gpu_count=0),
        git_commit='abc123',
    )

    assert bundle.backend == 'cpu'
    assert bundle.device_ids == []
    assert bundle.bundle_dir.parts[-4:] == ('coco-s2', 'openai-clip-vit-base-patch32', 'cpu', 'coco-index-ivf-pq')



def test_phase2a_index_suite_builds_multiple_families(tmp_path) -> None:
    image_paths = []
    for file_name in ('one.jpg', 'two.jpg'):
        image_path = tmp_path / file_name
        Image.new('RGB', (2, 2)).save(image_path)
        image_paths.append(image_path)

    engine = FakeEngine(image_paths)
    specs = [
        Phase2AIndexSpec(index_family=family, backend='cpu', output_root=tmp_path / 'outputs')
        for family in ('flat', 'pq')
    ]
    bundles = build_phase2a_index_suite(
        engine,
        specs,
        faiss_module=FakeFaissModule(gpu_count=0),
        git_commit='abc123',
        max_workers=2,
    )

    assert [bundle.spec.index_family for bundle in bundles] == ['flat', 'pq']
    assert [bundle.backend for bundle in bundles] == ['cpu', 'cpu']
    assert bundles[0].index_path.read_text(encoding='utf-8') == 'flat-ip-2'
    assert bundles[1].index_path.read_text(encoding='utf-8') == 'PQ32x8:2'


class FakeReadableIndex:
    def search(self, vectors, top_k):
        return (
            np.asarray([[0.9, 0.8]], dtype=np.float32),
            np.asarray([[1, 0]], dtype=np.int64),
        )


class FakeReadableFaiss:
    def read_index(self, path: str):
        return FakeReadableIndex()


def test_load_and_search_index_bundle_returns_ranked_metadata(tmp_path) -> None:
    bundle_dir = tmp_path / 'bundle'
    bundle_dir.mkdir()
    (bundle_dir / 'index.faiss').write_bytes(b'fake')
    (bundle_dir / 'manifest.json').write_text(
        json.dumps({'index_family': 'flat', 'nprobe': 32}),
        encoding='utf-8',
    )
    (bundle_dir / 'metrics.json').write_text('{}', encoding='utf-8')
    pd.DataFrame(
        [
            {
                'row_index': 0,
                'image_id': 10,
                'file_name': 'ten.jpg',
                'path': 'ten.jpg',
                'captions': ['caption ten'],
            },
            {
                'row_index': 1,
                'image_id': 20,
                'file_name': 'twenty.jpg',
                'path': 'twenty.jpg',
                'captions': ['caption twenty'],
            },
        ]
    ).to_parquet(bundle_dir / 'items.parquet', index=False)

    bundle = load_index_bundle(bundle_dir, faiss_module=FakeReadableFaiss())
    results = search_index_bundle(
        bundle,
        np.asarray([1.0, 0.0], dtype=np.float32),
        top_k=2,
    )

    assert [result['image_id'] for result in results] == [20, 10]
    assert results[0]['primary_caption'] == 'caption twenty'
    assert results[0]['score'] == pytest.approx(0.9)