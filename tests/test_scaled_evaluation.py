from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np

from multimodal_rag_failure_atlas import scaled_evaluation


def test_scaled_evaluation_uses_saved_indexes_and_writes_ci_report(
    tmp_path,
    monkeypatch,
) -> None:
    manifest_path = tmp_path / 'queries.json'
    manifest_path.write_text(
        json.dumps(
            {
                'manifest_id': 'test-nested-v1',
                'query_sets': {'q2': {'count': 2}},
                'queries': [
                    {
                        'id': 'q1',
                        'query': 'first image',
                        'source_image_id': 1,
                        'sample_rank': 1,
                    },
                    {
                        'id': 'q2',
                        'query': 'second image',
                        'source_image_id': 2,
                        'sample_rank': 2,
                    },
                ],
            }
        ),
        encoding='utf-8',
    )
    build_summary_path = tmp_path / 'build-summary.json'
    build_summary_path.write_text(
        json.dumps(
            {
                'indexes': [
                    {
                        'index_family': family,
                        'backend': 'cpu',
                        'bundle_directory': family,
                        'index_size_bytes': 1000 if family == 'flat' else 500,
                        'bytes_per_vector': 500 if family == 'flat' else 250,
                        'concurrent_build_time_seconds': 0.1,
                    }
                    for family in scaled_evaluation.DEFAULT_INDEX_FAMILIES
                ]
            }
        ),
        encoding='utf-8',
    )

    monkeypatch.setattr(
        scaled_evaluation,
        'load_index_bundle',
        lambda path: SimpleNamespace(
            family=str(path),
            manifest={'embedding_model': 'openai/clip-vit-base-patch32'},
        ),
    )

    calls = {'count': 0}

    def fake_search(bundle, query_vector, *, top_k):
        calls['count'] += 1
        source_image_id = int(query_vector[0])
        if bundle.family in ('pq', 'opq', 'ivf-pq'):
            image_ids = [3, source_image_id]
        else:
            image_ids = [source_image_id, 3]
        return [
            {
                'image_id': image_id,
                'file_name': f'{image_id}.jpg',
                'path': f'{image_id}.jpg',
                'captions': [],
                'primary_caption': None,
                'score': 1.0 - rank * 0.1,
            }
            for rank, image_id in enumerate(image_ids[:top_k])
        ]

    monkeypatch.setattr(scaled_evaluation, 'search_index_bundle', fake_search)

    run = scaled_evaluation.run_scaled_evaluation(
        query_manifest_path=manifest_path,
        query_set='q2',
        build_summary_path=build_summary_path,
        output_root=tmp_path / 'outputs',
        top_k=2,
        bootstrap_resamples=50,
        semantic_judge=None,
        text_encoder=lambda texts: np.asarray([[1.0], [2.0]], dtype=np.float32),
    )

    assert calls['count'] == 15
    assert run.summary['flat']['exact_neighbor_recovery_at_k'] == 1.0
    assert run.summary['flat']['source_image_top1_accuracy'] == 1.0
    assert run.summary['pq']['exact_neighbor_recovery_at_k'] == 1.0
    assert run.summary['pq']['exact_top1_agreement'] == 0.0
    assert run.summary['pq']['source_image_top1_accuracy'] == 0.0
    assert run.summary['pq']['source_image_hit_at_k'] == 1.0
    assert run.summary['pq']['semantic_precision_at_k'] is None
    assert run.summary['pq']['median_semantic_precision_at_k'] is None
    assert (
        run.summary['flat']['confidence_intervals_95']['mean_query_latency_ms']
        is not None
    )
    assert (
        run.summary['flat']['confidence_intervals_95']['p95_query_latency_ms']
        is not None
    )
    assert run.results_path.exists()
    assert run.summary_path.exists()
    assert run.report_path.exists()
    report = run.report_path.read_text(encoding='utf-8')
    assert 'Retrieval quality, speed, and storage on Q2' in report
    assert 'Semantic retrieval quality' in report
    assert 'Speed and storage' in report
    assert 'Index fidelity checks' in report
    assert 'Median relevant images' in report
    assert 'Source-image Hit@2' in report
    assert '95% CI' in report
    assert 'How each number is measured' in report
    assert 'Caption encoding and multimodal judging are not included.' in report
