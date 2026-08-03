import json

import pytest
import torch

from multimodal_rag_failure_atlas.experiment import (
    ImageSearch,
    calculate_metrics,
    ground_truth_ranks,
    load_coco_sample,
)


def test_coco_sample_is_reproducible(tmp_path) -> None:
    images = [
        {'id': image_id, 'file_name': f'{image_id}.jpg'}
        for image_id in range(1, 6)
    ]
    captions = [
        {'id': image_id, 'image_id': image_id, 'caption': f'image {image_id}'}
        for image_id in range(1, 6)
    ]
    annotations = tmp_path / 'captions.json'
    annotations.write_text(
        json.dumps({'images': images, 'annotations': captions}),
        encoding='utf-8',
    )

    first = load_coco_sample(
        annotations,
        tmp_path,
        sample_size=3,
        seed=17,
    )
    second = load_coco_sample(
        annotations,
        tmp_path,
        sample_size=3,
        seed=17,
    )

    assert first == second
    assert len(first[0]) == 3
    assert len(first[1]) == 3


def test_metrics_are_calculated_from_ground_truth_ranks() -> None:
    metrics = calculate_metrics([1, 2, 10, 20])

    assert metrics['recall_at_1'] == 0.25
    assert metrics['recall_at_5'] == 0.5
    assert metrics['recall_at_10'] == 0.75
    assert metrics['mrr'] == pytest.approx((1 + 0.5 + 0.1 + 0.05) / 4)
    assert metrics['mean_rank'] == 8.25
    assert metrics['median_rank'] == 6.0


def test_ground_truth_ranks_use_stable_candidate_order_for_ties() -> None:
    similarities = torch.tensor(
        [
            [0.9, 0.8, 0.7],
            [0.5, 0.5, 0.4],
            [0.5, 0.5, 0.4],
        ]
    )
    relevant_indices = torch.tensor([1, 1, 0])

    ranks = ground_truth_ranks(similarities, relevant_indices)

    assert ranks.tolist() == [2, 2, 1]


class FakeSemanticJudge:
    model = 'test/judge'

    def judge(self, query: str, results):
        judged = []
        for result in results:
            grade = 2 if int(result['rank']) == 1 else 1
            judged.append(
                {
                    **result,
                    'semantic_grade': grade,
                    'semantic_label': 'highly relevant' if grade == 2 else 'semantically close',
                    'semantic_reason': 'Matches the query.' if grade == 2 else 'Related but not exact.',
                }
            )
        return judged


def test_evaluate_writes_semantic_metrics(tmp_path) -> None:
    engine = object.__new__(ImageSearch)
    engine.images = [
        {'id': 1, 'file_name': 'one.jpg', 'path': str(tmp_path / 'one.jpg')},
        {'id': 2, 'file_name': 'two.jpg', 'path': str(tmp_path / 'two.jpg')},
    ]
    engine.captions = [
        {'id': 11, 'image_id': 1, 'text': 'first caption'},
        {'id': 22, 'image_id': 2, 'text': 'second caption'},
    ]
    engine.captions_by_image_id = {
        1: ['first caption'],
        2: ['second caption'],
    }
    engine.seed = 17
    engine.model_name = 'test/clip'
    engine.device = torch.device('cpu')
    engine.image_vectors = torch.tensor(
        [
            [1.0, 0.0],
            [0.0, 1.0],
        ]
    )
    engine._encode_texts = lambda texts, batch_size=64: torch.tensor(
        [
            [1.0, 0.0],
            [0.0, 1.0],
        ]
    )

    metrics = ImageSearch.evaluate(
        engine,
        tmp_path / 'outputs',
        similarity_batch_size=2,
        saved_top_k=2,
        semantic_judge=FakeSemanticJudge(),
    )

    assert metrics['semantic_judge_enabled'] is True
    assert metrics['semantic_judged_results'] == 4
    assert metrics['semantic_highly_relevant'] == 2
    assert metrics['semantic_semantically_close'] == 2
    assert metrics['semantic_irrelevant'] == 0
    assert metrics['semantic_mean_grade'] == 1.5
    assert metrics['semantic_ndcg_at_k'] == pytest.approx(1.0)
    assert (tmp_path / 'outputs' / 'results.csv').exists()
    assert (tmp_path / 'outputs' / 'metrics.json').exists()