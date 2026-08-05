from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from multimodal_rag_failure_atlas.judge_audit import (
    run_judge_audit,
    select_audit_pairs,
)


class FakeJudge:
    def __init__(self) -> None:
        self.batch_sizes: list[int] = []

    def judge(self, query: str, results):
        self.batch_sizes.append(len(results))
        result = results[0]
        return [
            {
                **result,
                'semantic_grade': 1,
                'semantic_label': 'semantically close',
                'semantic_reason': 'Single-image audit reason.',
            }
        ]


def _benchmark_payload(image_paths: list[Path]) -> dict[str, object]:
    runs = []
    families = ('flat', 'ivf-flat', 'pq', 'opq', 'ivf-pq')
    for query_number in range(2):
        query = {
            'id': f'query-{query_number}',
            'query': f'query text {query_number}',
            'category': 'control',
            'difficulty': 'easy',
            'expected_failure': 'none',
            'source': None,
            'notes': None,
            'gold_image_ids': None,
        }
        for family_number, family in enumerate(families):
            image_index = (query_number + family_number) % len(image_paths)
            runs.append(
                {
                    'query': query,
                    'index_family': family,
                    'latency_ms': 1.0,
                    'results': [
                        {
                            'rank': 1,
                            'image_id': image_index + 1,
                            'file_name': image_paths[image_index].name,
                            'path': str(image_paths[image_index]),
                            'captions': ['test caption'],
                            'primary_caption': 'test caption',
                            'score': 0.5,
                            'semantic_grade': 2 if family == 'flat' else 0,
                            'semantic_label': (
                                'highly relevant' if family == 'flat' else 'irrelevant'
                            ),
                            'semantic_reason': 'Original reason.',
                        }
                    ],
                    'judge_errors': [],
                }
            )
    return {'configuration': {}, 'summary': {}, 'runs': runs}


def test_select_audit_pairs_starts_with_flat_top_results(tmp_path) -> None:
    image_paths = [tmp_path / f'{index}.jpg' for index in range(3)]
    payload = _benchmark_payload(image_paths)

    pairs = select_audit_pairs(payload['runs'], limit=4)

    assert len(pairs) == 4
    assert [pair['source_index'] for pair in pairs[:2]] == ['flat', 'flat']
    assert len({(pair['query_id'], pair['image_id']) for pair in pairs}) == 4


def test_run_judge_audit_uses_single_image_calls_and_writes_report(tmp_path) -> None:
    image_paths = []
    for index in range(3):
        image_path = tmp_path / f'{index}.jpg'
        Image.new('RGB', (4, 4)).save(image_path)
        image_paths.append(image_path)

    benchmark_path = tmp_path / 'results.json'
    benchmark_path.write_text(
        json.dumps(_benchmark_payload(image_paths)),
        encoding='utf-8',
    )
    judge = FakeJudge()

    run = run_judge_audit(
        benchmark_path=benchmark_path,
        output_directory=tmp_path / 'audit',
        semantic_judge=judge,
        limit=4,
    )

    assert judge.batch_sizes == [1, 1, 1, 1]
    assert run.summary['selected_pairs'] == 4
    assert run.summary['completed_audits'] == 4
    assert run.audit_path.exists()
    assert run.csv_path.exists()
    assert run.summary_path.exists()
    assert run.report_path.exists()
    assert 'Single-image semantic judge audit' in run.report_path.read_text(encoding='utf-8')
    assert (run.output_directory / 'images' / image_paths[0].name).exists()

    run_judge_audit(
        benchmark_path=benchmark_path,
        output_directory=tmp_path / 'audit',
        semantic_judge=judge,
        limit=4,
    )

    assert judge.batch_sizes == [1, 1, 1, 1]
