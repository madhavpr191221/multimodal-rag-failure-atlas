from __future__ import annotations

from multimodal_rag_failure_atlas.failure_decomposition import (
    classify_lost_neighbor,
    render_failure_report,
)
from multimodal_rag_failure_atlas.judge import FailureAuditResponse


def test_failure_audit_schema_accepts_only_controlled_fields() -> None:
    audit = FailureAuditResponse.model_validate(
        {
            'preferred': 'flat',
            'approximate_grade': 0,
            'severity': 'major',
            'visual_failure_type': 'action',
            'reason': 'The approximate image shows a different action.',
        }
    )

    assert audit.approximate_grade == 0
    assert audit.visual_failure_type == 'action'


def test_failure_labels_distinguish_routing_and_quantized_displacement() -> None:
    routing = classify_lost_neighbor(
        family='ivf-pq',
        target_image_id=9,
        normal_top_k_ids=[1, 2, 3, 4, 5],
        normal_candidate_ids=[1, 2, 3, 4, 5, 6],
        reranked_top_k_ids=[1, 2, 3, 4, 5],
        exhaustive_candidate_ids=[1, 2, 3, 4, 5, 9],
    )
    displaced = classify_lost_neighbor(
        family='pq',
        target_image_id=9,
        normal_top_k_ids=[1, 2, 3, 4, 5],
        normal_candidate_ids=[1, 2, 3, 4, 5, 9],
        reranked_top_k_ids=[9, 1, 2, 3, 4],
        exhaustive_candidate_ids=[1, 2, 3, 4, 5, 9],
    )
    severe = classify_lost_neighbor(
        family='opq',
        target_image_id=9,
        normal_top_k_ids=[1, 2, 3, 4, 5],
        normal_candidate_ids=[1, 2, 3, 4, 5, 6],
        reranked_top_k_ids=[1, 2, 3, 4, 5],
        exhaustive_candidate_ids=[1, 2, 3, 4, 5, 6],
    )

    assert routing == 'routing_omission'
    assert displaced == 'quantized_rank_displacement'
    assert severe == 'severe_quantization_displacement'


def test_failure_report_renders_tables_and_vlm_fields() -> None:
    summary = {}
    for family in ('flat', 'ivf-flat', 'pq', 'opq', 'ivf-pq'):
        summary[family] = {
            'exact_neighbor_recovery_at_k': 1.0,
            'flat_neighbor_coverage_at_candidate_k': 1.0,
            'reranked_recovery_at_k': 1.0,
            'reranking_gain': 0.0,
            'exhaustive_ivf_recovery_at_k': 1.0,
            'routing_gain': 0.0,
            'failure_counts': {},
            'reconstruction': None,
        }
    for family in ('pq', 'opq', 'ivf-pq'):
        summary[family]['reconstruction'] = {
            'mean_reconstruction_error': 0.1,
            'p95_reconstruction_error': 0.2,
            'mean_error_recovered_neighbors': 0.09,
            'mean_error_lost_neighbors': 0.15,
        }
    result = {
        'image_id': 1,
        'file_name': '1.jpg',
        'path': '1.jpg',
    }
    cases = [
        {
            'case_id': 'pq-q1',
            'index_family': 'pq',
            'query': {'id': 'q1', 'query': 'a dog'},
            'flat_result': result,
            'approximate_result': result,
            'mechanical_cause': 'quantized_rank_displacement',
            'comparison': {
                'preferred': 'flat',
                'approximate_grade': 0,
                'severity': 'major',
                'visual_failure_type': 'action',
                'reason': 'The action is wrong.',
            },
        }
    ]

    report = render_failure_report(
        summary,
        cases,
        query_count=1000,
        top_k=5,
        candidate_k=50,
        comparison_errors=[],
    )

    assert 'Recovery decomposition' in report
    assert 'Mechanical failure counts' in report
    assert 'Reconstruction error' in report
    assert 'VLM comparison audit' in report
    assert 'How every quantity is measured' in report
    assert 'Top-5 improvement from searching all IVF clusters' in report
    assert 'although it may still have found useful images deeper' in report
    assert 'There are 5,000 Flat reference-neighbour positions' in report
    assert 'Total lost neighbours' in report
    assert 'describe the audit examples only' in report
    assert 'major' in report
    assert 'action' in report
