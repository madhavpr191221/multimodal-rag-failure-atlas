from __future__ import annotations

import asyncio

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from multimodal_rag_failure_atlas import index_benchmark


class FakeEngine:
    model_name = 'test/clip'
    seed = 17

    def __init__(self, image_paths: list[Path]) -> None:
        self.images = [
            {'id': index, 'file_name': path.name, 'path': str(path)}
            for index, path in enumerate(image_paths, start=1)
        ]
        self.image_vectors = np.ones((len(image_paths), 2), dtype=np.float32)

    def encode_texts(self, texts: list[str]):
        return np.ones((len(texts), 2), dtype=np.float32)


class FakeJudge:
    def __init__(self) -> None:
        self.calls = 0
        self.judged_image_ids: list[int] = []
        self.seen_ranks: list[list[int]] = []

    def judge(self, query: str, results):
        self.calls += 1
        self.seen_ranks.append([int(result['rank']) for result in results])
        judged = []
        for result in results:
            self.judged_image_ids.append(int(result['image_id']))
            judged.append(
                {
                    **result,
                    'semantic_grade': 2 if result['image_id'] == 1 else 1,
                    'semantic_label': (
                        'highly relevant'
                        if result['image_id'] == 1
                        else 'semantically close'
                    ),
                    'semantic_reason': 'Relevant test image.',
                }
            )
        return judged


def test_index_benchmark_reuses_judgments_and_writes_report(tmp_path, monkeypatch) -> None:
    image_paths = []
    for index in range(1, 4):
        path = tmp_path / f'{index}.jpg'
        Image.new('RGB', (4, 4)).save(path)
        image_paths.append(path)

    queries_path = tmp_path / 'queries.json'
    queries_path.write_text(
        json.dumps(
            {
                'queries': [
                    {
                        'id': 'query-1',
                        'query': 'A test image',
                        'category': 'control',
                        'difficulty': 'easy',
                        'expected_failure': 'none',
                    }
                ]
            }
        ),
        encoding='utf-8',
    )

    build_results = [
        SimpleNamespace(
            spec=SimpleNamespace(index_family=family),
            bundle_dir=Path(family),
            index_size_bytes=1024,
            build_time_seconds=0.1,
            backend='cpu',
        )
        for family in index_benchmark.DEFAULT_INDEX_FAMILIES
    ]
    monkeypatch.setattr(
        index_benchmark,
        'build_phase2a_index_suite',
        lambda engine, specs: build_results,
    )
    monkeypatch.setattr(index_benchmark, 'load_index_bundle', lambda path: path.name)

    def fake_search(bundle, query_vector, *, top_k):
        image_ids = [1, 2] if bundle == 'flat' else [1, 3]
        return [
            {
                'image_id': image_id,
                'file_name': image_paths[image_id - 1].name,
                'path': str(image_paths[image_id - 1]),
                'captions': [f'caption {image_id}'],
                'primary_caption': f'caption {image_id}',
                'score': 1.0 - rank * 0.1,
            }
            for rank, image_id in enumerate(image_ids[:top_k])
        ]

    monkeypatch.setattr(index_benchmark, 'search_index_bundle', fake_search)
    judge = FakeJudge()

    run = index_benchmark.run_index_benchmark(
        FakeEngine(image_paths),
        queries_path=queries_path,
        output_directory=tmp_path / 'outputs',
        top_k=2,
        limit=1,
        semantic_judge=judge,
        judge_batch_size=10,
        index_config_path=None,
    )

    assert judge.calls == 1
    assert sorted(judge.judged_image_ids) == [1, 2, 3]
    assert judge.seen_ranks == [[1, 2, 3]]
    assert run.summary['flat']['ann_recall_at_k'] == 1.0
    assert run.summary['pq']['ann_recall_at_k'] == 0.5
    assert run.summary['flat']['semantic_precision_at_k'] == 1.0
    assert run.summary['flat']['highly_relevant_precision_at_k'] == 0.5
    assert run.summary['flat']['semantic_hit_at_k'] == 1.0
    assert run.summary['flat']['bytes_per_vector'] == 1024 / 3
    assert run.summary['flat']['compression_ratio_vs_flat'] == 1.0
    assert run.results_path.exists()
    assert run.summary_path.exists()
    assert run.report_path.exists()
    report = run.report_path.read_text(encoding='utf-8')
    assert 'FAISS index comparison' in report
    assert 'ANN Recall@2 vs exact Flat' in report
    assert 'P95 query latency (ms)' in report
    assert 'Compression vs Flat' in report
    assert 'images/1.jpg' in report


class FakeAsyncJudge:
    def __init__(self) -> None:
        self.calls = 0
        self.active = 0
        self.max_active = 0
        self.batch_sizes: list[int] = []

    async def judge_async(self, query: str, results):
        self.calls += 1
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        self.batch_sizes.append(len(results))
        await asyncio.sleep(0.01)
        self.active -= 1
        result = results[0]
        return [
            {
                **result,
                'semantic_grade': 2,
                'semantic_label': 'highly relevant',
                'semantic_reason': 'Relevant test image.',
            }
        ]


def test_async_judging_deduplicates_pairs_and_respects_concurrency() -> None:
    shared = {
        'image_id': 1,
        'file_name': '1.jpg',
        'path': '1.jpg',
        'rank': 1,
        'score': 1.0,
    }
    second = {
        'image_id': 2,
        'file_name': '2.jpg',
        'path': '2.jpg',
        'rank': 2,
        'score': 0.9,
    }
    runs = [
        {
            'query': {'id': 'q1', 'query': 'a dog'},
            'index_family': 'flat',
            'results': [dict(shared), dict(second)],
        },
        {
            'query': {'id': 'q1', 'query': 'a dog'},
            'index_family': 'pq',
            'results': [dict(shared), dict(second)],
        },
    ]
    judge = FakeAsyncJudge()

    errors = asyncio.run(
        index_benchmark._judge_runs_async(runs, judge, max_concurrency=2)
    )

    assert errors == []
    assert judge.calls == 2
    assert judge.batch_sizes == [1, 1]
    assert judge.max_active == 2
    assert all(
        result['semantic_grade'] == 2
        for run in runs
        for result in run['results']
    )

def test_frozen_index_config_has_consistent_derived_values() -> None:
    config = index_benchmark.load_frozen_index_config(
        index_benchmark.DEFAULT_FROZEN_INDEX_CONFIG
    )

    assert config['config_id'] == 'coco-clip-5000-index-suite-v1'
    assert config['dataset']['training_vectors'] == 5000
    assert config['dataset']['indexed_vectors'] == 5000
    assert config['ivf']['nlist'] == 128
    assert config['pq']['centroids_per_subquantizer'] == 64
    assert config['pq']['code_bytes_per_vector'] == 24
    assert len(config['sha256']) == 64