from __future__ import annotations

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
    )

    assert judge.calls == 1
    assert sorted(judge.judged_image_ids) == [1, 2, 3]
    assert judge.seen_ranks == [[1, 2, 3]]
    assert run.summary['flat']['semantic_recall_at_k'] == 1.0
    assert run.summary['pq']['mean_overlap_with_flat_at_k'] == 0.5
    assert run.results_path.exists()
    assert run.summary_path.exists()
    assert run.report_path.exists()
    report = run.report_path.read_text(encoding='utf-8')
    assert 'FAISS index comparison' in report
    assert 'images/1.jpg' in report
