from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import pandas as pd


DEFAULT_INDEX_ITEMS = Path(
    'outputs/phase2/index-build-v1/indexes/coco-s5000/'
    'openai-clip-vit-base-patch32/cpu/coco-index-flat/items.parquet'
)
DEFAULT_QUERY_MANIFEST = Path(
    'data/benchmarks/coco_caption_queries_seed17.json'
)
DEFAULT_QUERY_SET_SIZES = (50, 100, 1000)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def build_nested_caption_manifest(
    *,
    annotations_path: str | Path,
    index_items_path: str | Path,
    output_path: str | Path,
    seed: int = 17,
    query_set_sizes: tuple[int, ...] = DEFAULT_QUERY_SET_SIZES,
) -> dict[str, object]:
    annotations_path = Path(annotations_path)
    index_items_path = Path(index_items_path)
    output_path = Path(output_path)

    sizes = tuple(sorted(set(query_set_sizes)))
    if not sizes or sizes[0] <= 0:
        raise ValueError('query set sizes must contain positive integers')

    items = pd.read_parquet(
        index_items_path,
        columns=['row_index', 'image_id', 'file_name'],
    )
    if items['image_id'].duplicated().any():
        raise ValueError('index metadata contains duplicate image IDs')

    indexed_images = {
        int(row.image_id): {
            'row_index': int(row.row_index),
            'file_name': str(row.file_name),
        }
        for row in items.itertuples(index=False)
    }
    maximum_size = sizes[-1]
    if maximum_size > len(indexed_images):
        raise ValueError('largest query set exceeds the indexed image count')

    source = json.loads(annotations_path.read_text(encoding='utf-8'))
    captions_by_image_id: dict[int, list[dict[str, object]]] = {}
    for annotation in source['annotations']:
        image_id = int(annotation['image_id'])
        if image_id not in indexed_images:
            continue
        captions_by_image_id.setdefault(image_id, []).append(
            {
                'caption_id': int(annotation['id']),
                'text': str(annotation['caption']).strip(),
            }
        )

    missing_caption_ids = sorted(set(indexed_images) - set(captions_by_image_id))
    if missing_caption_ids:
        raise ValueError(
            f'{len(missing_caption_ids)} indexed images have no source captions'
        )

    selected_image_ids = random.Random(seed).sample(
        sorted(indexed_images),
        maximum_size,
    )
    queries: list[dict[str, object]] = []
    for sample_rank, image_id in enumerate(selected_image_ids, start=1):
        captions = sorted(
            captions_by_image_id[image_id],
            key=lambda caption: int(caption['caption_id']),
        )
        caption = random.Random((seed << 32) ^ image_id).choice(captions)
        memberships = [f'q{size}' for size in sizes if sample_rank <= size]
        image = indexed_images[image_id]
        queries.append(
            {
                'id': f"coco-val2017-caption-{caption['caption_id']}",
                'query': caption['text'],
                'caption_id': caption['caption_id'],
                'source_image_id': image_id,
                'source_file_name': image['file_name'],
                'source_row_index': image['row_index'],
                'sample_rank': sample_rank,
                'query_sets': memberships,
            }
        )

    payload: dict[str, object] = {
        'manifest_id': f'coco-caption-queries-seed{seed}-nested-v1',
        'version': 1,
        'dataset': 'coco',
        'split': 'val2017',
        'seed': seed,
        'selection': {
            'unit': 'one caption from each distinct indexed image',
            'image_sampling': 'Python random.sample over sorted indexed image IDs',
            'caption_sampling': 'deterministic per-image seeded choice',
            'nesting': 'each smaller query set is a prefix of the largest set',
        },
        'query_sets': {
            f'q{size}': {
                'count': size,
                'sample_rank_lte': size,
            }
            for size in sizes
        },
        'source': {
            'annotations_path': str(annotations_path),
            'annotations_sha256': _sha256(annotations_path),
            'index_items_path': str(index_items_path),
            'index_items_sha256': _sha256(index_items_path),
            'indexed_image_count': len(indexed_images),
        },
        'queries': queries,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + '\n',
        encoding='utf-8',
    )
    return payload
