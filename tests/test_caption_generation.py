import pytest

from multimodal_rag_failure_atlas.caption_generation import build_generation_prompt
from multimodal_rag_failure_atlas.judge import GenerationJudgment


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
