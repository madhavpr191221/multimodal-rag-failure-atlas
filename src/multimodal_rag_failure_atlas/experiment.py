from __future__ import annotations

import csv
import json
import random
import statistics
from pathlib import Path

import torch
import torch.nn.functional as functional
from PIL import Image
from qdrant_client import QdrantClient, models
from torch import Tensor
from tqdm import tqdm
from transformers import AutoModel, AutoProcessor


DEFAULT_ANNOTATIONS = Path('data/coco/annotations/captions_val2017.json')
DEFAULT_IMAGES = Path('data/coco/images/val2017')
DEFAULT_MODEL = 'openai/clip-vit-base-patch32'
COLLECTION_NAME = 'images'


def load_coco_sample(
    annotations_path: str | Path,
    images_directory: str | Path,
    *,
    sample_size: int,
    seed: int,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    annotations_path = Path(annotations_path)
    images_directory = Path(images_directory)
    source = json.loads(annotations_path.read_text(encoding='utf-8'))
    source_images = source['images']
    source_captions = source['annotations']

    if sample_size <= 0 or sample_size > len(source_images):
        raise ValueError('sample_size must be between 1 and the number of images')

    image_by_id = {image['id']: image for image in source_images}
    selected_ids = set(
        random.Random(seed).sample(sorted(image_by_id), sample_size)
    )
    images = [
        {
            'id': image_id,
            'file_name': image_by_id[image_id]['file_name'],
            'path': str(images_directory / image_by_id[image_id]['file_name']),
        }
        for image_id in sorted(selected_ids)
    ]
    captions = [
        {
            'id': caption['id'],
            'image_id': caption['image_id'],
            'text': caption['caption'],
        }
        for caption in sorted(source_captions, key=lambda item: item['id'])
        if caption['image_id'] in selected_ids
    ]
    return images, captions


def calculate_metrics(ranks: list[int]) -> dict[str, float]:
    if not ranks:
        raise ValueError('ranks must not be empty')
    count = len(ranks)
    return {
        'recall_at_1': sum(rank <= 1 for rank in ranks) / count,
        'recall_at_5': sum(rank <= 5 for rank in ranks) / count,
        'recall_at_10': sum(rank <= 10 for rank in ranks) / count,
        'mrr': sum(1 / rank for rank in ranks) / count,
        'mean_rank': statistics.mean(ranks),
        'median_rank': statistics.median(ranks),
    }


def _feature_tensor(output: object) -> Tensor:
    if isinstance(output, Tensor):
        return output
    pooler_output = getattr(output, 'pooler_output', None)
    if isinstance(pooler_output, Tensor):
        return pooler_output
    if isinstance(output, tuple) and output and isinstance(output[0], Tensor):
        return output[0]
    raise TypeError('CLIP output does not contain a feature tensor')


class ImageSearch:
    def __init__(
        self,
        *,
        annotations_path: str | Path = DEFAULT_ANNOTATIONS,
        images_directory: str | Path = DEFAULT_IMAGES,
        sample_size: int = 100,
        seed: int = 17,
        model_name: str = DEFAULT_MODEL,
        device: str = 'auto',
        image_batch_size: int = 32,
    ) -> None:
        self.images, self.captions = load_coco_sample(
            annotations_path,
            images_directory,
            sample_size=sample_size,
            seed=seed,
        )
        captions_by_image_id: dict[int, list[str]] = {}
        for caption in self.captions:
            image_id = int(caption['image_id'])
            captions_by_image_id.setdefault(image_id, []).append(str(caption['text']))
        self.sample_size = sample_size
        self.seed = seed
        self.model_name = model_name
        if device == 'auto':
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.device = torch.device(device)
        self.processor = AutoProcessor.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()

        image_vectors = self._encode_images(
            [Path(image['path']) for image in self.images],
            batch_size=image_batch_size,
        )
        self.client = QdrantClient(':memory:')
        self.client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=models.VectorParams(
                size=image_vectors.shape[1],
                distance=models.Distance.COSINE,
            ),
        )
        self.client.upsert(
            collection_name=COLLECTION_NAME,
            wait=True,
            points=[
                models.PointStruct(
                    id=int(image['id']),
                    vector=vector.tolist(),
                    payload={
                        'file_name': image['file_name'],
                        'path': image['path'],
                        'captions': captions_by_image_id.get(int(image['id']), []),
                    },
                )
                for image, vector in zip(self.images, image_vectors, strict=True)
            ],
        )

    def _encode_images(self, paths: list[Path], *, batch_size: int) -> Tensor:
        batches: list[Tensor] = []
        for start in tqdm(
            range(0, len(paths), batch_size),
            desc='Encoding images',
            unit='batch',
        ):
            images = []
            for path in paths[start : start + batch_size]:
                with Image.open(path) as image:
                    images.append(image.convert('RGB').copy())
            inputs = self.processor(images=images, return_tensors='pt')
            inputs = {
                name: value.to(self.device)
                for name, value in inputs.items()
                if isinstance(value, Tensor)
            }
            with torch.inference_mode():
                output = self.model.get_image_features(**inputs)
            batches.append(
                functional.normalize(_feature_tensor(output).float(), dim=-1).cpu()
            )
        return torch.cat(batches)

    def _encode_texts(self, texts: list[str], *, batch_size: int = 64) -> Tensor:
        batches: list[Tensor] = []
        for start in range(0, len(texts), batch_size):
            inputs = self.processor(
                text=texts[start : start + batch_size],
                padding=True,
                truncation=True,
                return_tensors='pt',
            )
            inputs = {
                name: value.to(self.device)
                for name, value in inputs.items()
                if isinstance(value, Tensor)
            }
            with torch.inference_mode():
                output = self.model.get_text_features(**inputs)
            batches.append(
                functional.normalize(_feature_tensor(output).float(), dim=-1).cpu()
            )
        return torch.cat(batches)

    def _query_vector(self, vector: Tensor, *, top_k: int) -> list[dict[str, object]]:
        response = self.client.query_points(
            collection_name=COLLECTION_NAME,
            query=vector.tolist(),
            limit=min(top_k, len(self.images)),
            with_payload=True,
            search_params=models.SearchParams(exact=True),
        )
        return [
            {
                'image_id': int(point.id),
                'file_name': point.payload['file_name'],
                'path': point.payload['path'],
                'captions': point.payload.get('captions', []),
                'score': float(point.score),
            }
            for point in response.points
        ]

    def search(self, caption: str, *, top_k: int = 5) -> list[dict[str, object]]:
        if not caption.strip():
            raise ValueError('caption must not be empty')
        if top_k <= 0:
            raise ValueError('top_k must be positive')
        vector = self._encode_texts([caption])[0]
        return self._query_vector(vector, top_k=top_k)

    def evaluate(self, output_directory: str | Path = 'outputs') -> dict[str, object]:
        output_directory = Path(output_directory)
        output_directory.mkdir(parents=True, exist_ok=True)
        vectors = self._encode_texts(
            [str(caption['text']) for caption in self.captions]
        )
        ranks: list[int] = []
        rows: list[dict[str, object]] = []

        for caption, vector in tqdm(
            zip(self.captions, vectors, strict=True),
            total=len(self.captions),
            desc='Evaluating captions',
            unit='caption',
        ):
            results = self._query_vector(vector, top_k=len(self.images))
            ground_truth_id = int(caption['image_id'])
            ground_truth_rank = next(
                rank
                for rank, result in enumerate(results, start=1)
                if result['image_id'] == ground_truth_id
            )
            ground_truth_result = results[ground_truth_rank - 1]
            predicted = results[0]
            ranks.append(ground_truth_rank)
            rows.append(
                {
                    'caption': caption['text'],
                    'ground_truth_image': ground_truth_result['file_name'],
                    'predicted_image': predicted['file_name'],
                    'ground_truth_rank': ground_truth_rank,
                    'ground_truth_score': ground_truth_result['score'],
                    'predicted_score': predicted['score'],
                }
            )

        metrics = calculate_metrics(ranks)
        metrics.update(
            {
                'images': len(self.images),
                'captions': len(self.captions),
                'seed': self.seed,
                'model': self.model_name,
            }
        )
        with (output_directory / 'results.csv').open(
            'w',
            encoding='utf-8',
            newline='',
        ) as file_handle:
            writer = csv.DictWriter(file_handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        (output_directory / 'metrics.json').write_text(
            json.dumps(metrics, indent=2),
            encoding='utf-8',
        )
        return metrics
