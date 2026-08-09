from pathlib import Path

import pytest

from multimodal_rag_failure_atlas.caption_generation import build_generation_prompt
from multimodal_rag_failure_atlas.generation_failure_analysis import (
    render_failure_report,
    select_failure_cases,
)
from multimodal_rag_failure_atlas.judge import GenerationFailureAudit, GenerationJudgment


def test_generation_prompt_keeps_query_and_retrieved_caption_order() -> None:
    prompt = build_generation_prompt(
        'A dog running through grass',
        [
            {'text': 'A dog jumping over a frisbee.'},
            {'text': 'A child running on a field.'},
        ],
    )

    assert prompt.index('A dog running through grass') < prompt.index('A dog jumping')
    assert prompt.index('A dog jumping') < prompt.index('A child running')


def test_generation_judgment_rejects_invalid_scores_and_extra_fields() -> None:
    with pytest.raises(ValueError):
        GenerationJudgment.model_validate(
            {
                'query_fidelity': 6,
                'query_fidelity_reason': 'bad',
                'attribute_relation_fidelity': 3,
                'attribute_relation_fidelity_reason': 'mixed',
                'visual_coherence': 4,
                'visual_coherence_reason': 'coherent',
                'unsupported_details': [],
                'contradictions': [],
                'overall_reason': 'bad score',
            }
        )

    with pytest.raises(ValueError):
        GenerationJudgment.model_validate(
            {
                'query_fidelity': 5,
                'query_fidelity_reason': 'good',
                'attribute_relation_fidelity': 5,
                'attribute_relation_fidelity_reason': 'good',
                'visual_coherence': 5,
                'visual_coherence_reason': 'good',
                'unsupported_details': [],
                'contradictions': [],
                'overall_reason': 'good',
                'extra': 'not allowed',
            }
        )


def test_generation_failure_audit_accepts_controlled_category() -> None:
    audit = GenerationFailureAudit.model_validate(
        {
            'failure_category': 'caption_contamination',
            'severity': 'major',
            'reason': 'An unrelated food caption appears to steer the output.',
            'retrieval_evidence': 'The retrieved captions mention food rather than the query object.',
            'generation_evidence': 'The generated image contains food and no requested object.',
            'confidence': 'high',
        }
    )
    assert audit.failure_category == 'caption_contamination'


def test_select_failure_cases_returns_worst_three_per_index() -> None:
    records = []
    for index_family in ('flat', 'pq'):
        for query_index in range(5):
            records.append(
                {
                    'query_id': f'{index_family}-{query_index}',
                    'index_family': index_family,
                    'query': 'query',
                    'judgment': {
                        'query_fidelity': query_index + 1,
                        'attribute_relation_fidelity': 5,
                        'contradictions': [],
                    },
                }
            )
    selected = select_failure_cases(records, cases_per_index=3)
    assert [record['query_id'] for record in selected] == [
        'flat-0', 'flat-1', 'flat-2', 'pq-0', 'pq-1', 'pq-2'
    ]


def test_render_failure_report_contains_case_and_caption() -> None:
    records = [
        {
            'query_id': 'q1',
            'index_family': 'pq',
            'query': 'A dog under a table',
            'image_path': 'images/q1/pq.png',
            'retrieved_captions': [{'text': 'A dog beside a chair.'}],
            'judgment': {
                'query_fidelity': 2,
                'attribute_relation_fidelity': 2,
                'visual_coherence': 4,
                'contradictions': ['The dog is not under the table.'],
            },
        }
    ]
    report = render_failure_report(
        records=records,
        audits=[
            {
                'query_id': 'q1',
                'index_family': 'pq',
                'audit': {
                    'failure_category': 'action_or_relation_loss',
                    'severity': 'major',
                    'confidence': 'high',
                    'reason': 'The relation is wrong.',
                    'retrieval_evidence': 'The caption says beside.',
                    'generation_evidence': 'The dog is beside the table.',
                },
            }
        ],
        output_directory=Path('.'),
    )
    assert 'action_or_relation_loss' in report
    assert 'A dog beside a chair.' in report
