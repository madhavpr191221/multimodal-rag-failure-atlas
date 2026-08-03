import json

import pytest

from multimodal_rag_failure_atlas.experiment import (
    calculate_metrics,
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
