from __future__ import annotations

import json

import pandas as pd

from multimodal_rag_failure_atlas.query_manifest import (
    build_nested_caption_manifest,
)


def test_build_nested_caption_manifest_is_deterministic_and_nested(tmp_path) -> None:
    annotations_path = tmp_path / 'captions.json'
    annotations_path.write_text(
        json.dumps(
            {
                'annotations': [
                    {
                        'id': image_id * 10 + caption_number,
                        'image_id': image_id,
                        'caption': f'image {image_id} caption {caption_number}',
                    }
                    for image_id in range(1, 7)
                    for caption_number in range(1, 3)
                ]
            }
        ),
        encoding='utf-8',
    )
    index_items_path = tmp_path / 'items.parquet'
    pd.DataFrame(
        [
            {
                'row_index': row_index,
                'image_id': image_id,
                'file_name': f'{image_id:012d}.jpg',
            }
            for row_index, image_id in enumerate(range(1, 7))
        ]
    ).to_parquet(index_items_path, index=False)

    first_path = tmp_path / 'first.json'
    second_path = tmp_path / 'second.json'
    first = build_nested_caption_manifest(
        annotations_path=annotations_path,
        index_items_path=index_items_path,
        output_path=first_path,
        seed=17,
        query_set_sizes=(2, 4, 6),
    )
    second = build_nested_caption_manifest(
        annotations_path=annotations_path,
        index_items_path=index_items_path,
        output_path=second_path,
        seed=17,
        query_set_sizes=(2, 4, 6),
    )

    assert first == second
    assert first_path.read_bytes() == second_path.read_bytes()
    queries = first['queries']
    assert len(queries) == 6
    assert len({query['source_image_id'] for query in queries}) == 6
    assert [query['sample_rank'] for query in queries] == list(range(1, 7))
    assert all('q6' in query['query_sets'] for query in queries)
    assert [
        query['source_image_id'] for query in queries if 'q2' in query['query_sets']
    ] == [query['source_image_id'] for query in queries[:2]]
    assert [
        query['source_image_id'] for query in queries if 'q4' in query['query_sets']
    ] == [query['source_image_id'] for query in queries[:4]]
