import json
from pathlib import Path

from multimodal_rag_failure_atlas.retrieval_generation_link import (
    _generation_metrics,
    _render_report,
    _retrieval_metrics,
    _summarize,
)


def test_retrieval_metrics_separate_candidate_coverage_from_top_k_recovery() -> None:
    metrics = _retrieval_metrics(
        flat_top_k=[1, 2, 3, 4, 5],
        approximate_top_k=[1, 7, 8, 9, 10],
        approximate_candidates=[
            {'_row_index': row_index} for row_index in [1, 2, 3, 4, 5, 7]
        ],
        reranked_top_k=[1, 2, 3, 4, 5],
        top_k=5,
    )

    assert metrics == {
        'exact_neighbour_recovery_at_k': 0.2,
        'flat_neighbour_coverage_at_candidate_k': 1.0,
        'reranked_recovery_at_k': 1.0,
    }


def test_generation_metrics_handles_missing_judgment() -> None:
    assert _generation_metrics(None) == {
        'generation_query_fidelity': None,
        'generation_attribute_relation_fidelity': None,
        'generation_visual_coherence': None,
        'generation_latency_ms': None,
    }

    metrics = _generation_metrics(
        {
            'generation_latency_ms': 1234.5,
            'judgment': {
                'query_fidelity': 4,
                'attribute_relation_fidelity': 3,
                'visual_coherence': 5,
            },
        }
    )
    assert metrics['generation_query_fidelity'] == 4
    assert metrics['generation_attribute_relation_fidelity'] == 3
    assert metrics['generation_visual_coherence'] == 5


def test_summary_and_report_include_joined_metrics(tmp_path: Path) -> None:
    rows = [
        {
            'query_id': 'q1',
            'query': 'A dog running',
            'index_family': 'flat',
            'exact_neighbour_recovery_at_k': 1.0,
            'flat_neighbour_coverage_at_candidate_k': 1.0,
            'reranked_recovery_at_k': 1.0,
            'caption_search_latency_ms': 1.2,
            'retrieval_vlm_mean_grade': 2.0,
            'retrieval_vlm_highly_relevant_precision_at_k': 1.0,
            'retrieval_vlm_ndcg_at_k': 1.0,
            'generation_query_fidelity': 5,
            'generation_attribute_relation_fidelity': 4,
            'generation_visual_coherence': 4,
            'generation_latency_ms': 100.0,
            'retrieved_captions': [{'text': 'A dog running'}],
        }
    ]
    summary = {'flat': _summarize(rows)}
    report = _render_report(
        summary,
        rows,
        tmp_path,
        top_k=5,
        candidate_k=50,
        correlation=1.0,
    )

    assert 'Retrieval-to-generation link' in report
    assert 'A dog running' in report
    assert '100.0%' in report

    payload = {'summary': summary, 'rows': rows}
    json.dumps(payload)
