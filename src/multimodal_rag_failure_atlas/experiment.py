from __future__ import annotations

import csv
import json
import os
import random
import statistics
from pathlib import Path

import torch
import torch.nn.functional as functional
from PIL import Image
from qdrant_client import QdrantClient, models
from torch import Tensor
from tqdm import tqdm

from multimodal_rag_failure_atlas.judge import SemanticJudge, semantic_ndcg, summarize_judgments


DEFAULT_ANNOTATIONS = Path('data/coco/annotations/captions_val2017.json')
DEFAULT_IMAGES = Path('data/coco/images/val2017')
DEFAULT_MODEL = 'openai/clip-vit-base-patch32'
COLLECTION_NAME = 'images'


def _load_dotenv() -> None:
    env_path = Path.cwd() / '.env'
    if not env_path.exists():
        return

    for raw_line in env_path.read_text(encoding='utf-8').splitlines():
        line = raw_line.strip()
        if not line or line.startswith('#'):
            continue
        if line.startswith('export '):
            line = line[len('export '):].strip()
        if '=' not in line:
            continue
        key, value = line.split('=', 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def _hugging_face_token() -> str | None:
    _load_dotenv()
    return (
        os.environ.get('HF_TOKEN')
        or os.environ.get('HF_ACCESS_TOKEN')
        or os.environ.get('HUGGINGFACE_HUB_TOKEN')
    )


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

    image_by_id = {image['id']: image for image in source_images}
    if sample_size <= 0:
        selected_ids = set(image_by_id)
    else:
        if sample_size > len(source_images):
            raise ValueError('sample_size must be between 1 and the number of images')
        selected_ids = set(
            random.Random(seed).sample(sorted(image_by_id), sample_size)
        )
    images = [
        {
            'id': image_id,
            'file_name': image_by_id[image_id]['file_name'],
            'path': str(images_directory / image_by_id[image_id]['file_name']),
            'width': image_by_id[image_id].get('width'),
            'height': image_by_id[image_id].get('height'),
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


def ground_truth_ranks(
    similarities: Tensor,
    relevant_indices: Tensor,
) -> Tensor:
    if similarities.ndim != 2:
        raise ValueError('similarities must be a two-dimensional tensor')
    if similarities.shape[1] == 0:
        raise ValueError('similarities must contain at least one candidate')
    if relevant_indices.ndim != 1 or len(relevant_indices) != len(similarities):
        raise ValueError('relevant_indices must contain one index per query')
    if relevant_indices.numel() == 0:
        raise ValueError('relevant_indices must not be empty')

    relevant_indices = relevant_indices.to(
        device=similarities.device,
        dtype=torch.long,
    )
    if relevant_indices.min() < 0 or relevant_indices.max() >= similarities.shape[1]:
        raise ValueError('relevant index is outside the candidate matrix')

    relevant_scores = similarities.gather(1, relevant_indices[:, None])
    candidate_indices = torch.arange(
        similarities.shape[1],
        device=similarities.device,
    )
    higher_scores = similarities > relevant_scores
    earlier_ties = (similarities == relevant_scores) & (
        candidate_indices < relevant_indices[:, None]
    )
    return 1 + (higher_scores | earlier_ties).sum(dim=1)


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
        self.annotations_path = Path(annotations_path)
        self.images_directory = Path(images_directory)
        self.images, self.captions = load_coco_sample(
            self.annotations_path,
            self.images_directory,
            sample_size=sample_size,
            seed=seed,
        )
        captions_by_image_id: dict[int, list[str]] = {}
        for caption in self.captions:
            image_id = int(caption['image_id'])
            captions_by_image_id.setdefault(image_id, []).append(str(caption['text']))
        self.captions_by_image_id = captions_by_image_id
        self.sample_size = sample_size
        self.seed = seed
        self.model_name = model_name
        if device == 'auto':
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.device = torch.device(device)
        hf_token = _hugging_face_token()
        try:
            from transformers import AutoModel, AutoProcessor
        except Exception as error:
            raise RuntimeError(
                'transformers is required to build image embeddings. Install the project dependencies, then rerun.'
            ) from error
        self.processor = AutoProcessor.from_pretrained(model_name, token=hf_token)
        self.model = AutoModel.from_pretrained(model_name, token=hf_token).to(self.device)
        self.model.eval()

        self.image_vectors = self._encode_images(
            [Path(image['path']) for image in self.images],
            batch_size=image_batch_size,
        )
        self.client = QdrantClient(':memory:')
        self.client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=models.VectorParams(
                size=self.image_vectors.shape[1],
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
                for image, vector in zip(
                    self.images,
                    self.image_vectors,
                    strict=True,
                )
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

    def encode_texts(self, texts: list[str], *, batch_size: int = 64) -> Tensor:
        if not texts or any(not text.strip() for text in texts):
            raise ValueError('texts must contain at least one non-empty caption')
        if batch_size <= 0:
            raise ValueError('batch_size must be positive')
        return self._encode_texts(texts, batch_size=batch_size)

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
        vector = self.encode_texts([caption])[0]
        return self._query_vector(vector, top_k=top_k)

    def evaluate(
        self,
        output_directory: str | Path = 'outputs',
        *,
        similarity_batch_size: int = 256,
        saved_top_k: int = 10,
        semantic_judge: SemanticJudge | None = None,
    ) -> dict[str, object]:
        if similarity_batch_size <= 0:
            raise ValueError('similarity_batch_size must be positive')
        if saved_top_k <= 0:
            raise ValueError('saved_top_k must be positive')

        output_directory = Path(output_directory)
        output_directory.mkdir(parents=True, exist_ok=True)
        caption_vectors = self._encode_texts(
            [str(caption['text']) for caption in self.captions]
        )
        image_vectors = self.image_vectors.to(self.device)
        image_index_by_id = {
            int(image['id']): index
            for index, image in enumerate(self.images)
        }
        ranks: list[int] = []
        rows: list[dict[str, object]] = []
        semantic_summaries: list[dict[str, object]] = []
        semantic_ndcgs: list[float] = []

        for start in tqdm(
            range(0, len(self.captions), similarity_batch_size),
            desc='Ranking captions',
            unit='batch',
        ):
            end = min(start + similarity_batch_size, len(self.captions))
            batch_captions = self.captions[start:end]
            similarities = caption_vectors[start:end].to(self.device) @ image_vectors.T
            relevant_indices = torch.tensor(
                [
                    image_index_by_id[int(caption['image_id'])]
                    for caption in batch_captions
                ],
                device=self.device,
            )
            batch_ranks = ground_truth_ranks(similarities, relevant_indices)
            relevant_scores = similarities.gather(
                1,
                relevant_indices[:, None],
            ).squeeze(1)
            top_count = min(saved_top_k, len(self.images))
            top_scores, top_indices = similarities.topk(top_count, dim=1)

            for offset, caption in enumerate(batch_captions):
                ground_truth_index = int(relevant_indices[offset].item())
                ground_truth_rank = int(batch_ranks[offset].item())
                candidate_indices = top_indices[offset].tolist()
                candidate_scores = top_scores[offset].tolist()
                top_results = [
                    {
                        'rank': rank + 1,
                        'image_id': int(self.images[index]['id']),
                        'file_name': self.images[index]['file_name'],
                        'path': self.images[index]['path'],
                        'captions': self.captions_by_image_id.get(
                            int(self.images[index]['id']),
                            [],
                        ),
                        'score': float(candidate_scores[rank]),
                    }
                    for rank, index in enumerate(candidate_indices)
                ]
                judged_top_results = top_results
                semantic_summary = None
                semantic_score = None
                if semantic_judge is not None:
                    print(
                        f"Judging caption {start + offset + 1}/{len(self.captions)}: {caption['text'][:80]}",
                        flush=True,
                    )
                    judged_top_results = semantic_judge.judge(
                        str(caption['text']),
                        top_results,
                    )
                    print(
                        f"Finished caption {start + offset + 1}/{len(self.captions)}",
                        flush=True,
                    )
                    semantic_summary = summarize_judgments(judged_top_results)
                    semantic_score = semantic_ndcg(judged_top_results)
                    semantic_summaries.append(semantic_summary)
                    if semantic_score is not None:
                        semantic_ndcgs.append(semantic_score)
                ranks.append(ground_truth_rank)
                rows.append(
                    {
                        'caption_id': caption['id'],
                        'caption': caption['text'],
                        'ground_truth_image': self.images[ground_truth_index]['file_name'],
                        'ground_truth_rank': ground_truth_rank,
                        'ground_truth_score': float(relevant_scores[offset].item()),
                        'predicted_image': self.images[candidate_indices[0]]['file_name'],
                        'predicted_score': float(candidate_scores[0]),
                        'top_images': json.dumps(
                            [
                                self.images[index]['file_name']
                                for index in candidate_indices
                            ]
                        ),
                        'top_scores': json.dumps(candidate_scores),
                        'semantic_summary': json.dumps(semantic_summary)
                        if semantic_summary is not None
                        else None,
                        'semantic_ndcg_at_k': semantic_score,
                        'semantic_top1_grade': judged_top_results[0].get('semantic_grade')
                        if judged_top_results
                        else None,
                        'semantic_top1_label': judged_top_results[0].get('semantic_label')
                        if judged_top_results
                        else None,
                        'semantic_top1_reason': judged_top_results[0].get('semantic_reason')
                        if judged_top_results
                        else None,
                    }
                )

            del similarities

        metrics = calculate_metrics(ranks)
        metrics.update(
            {
                'images': len(self.images),
                'captions': len(self.captions),
                'seed': self.seed,
                'model': self.model_name,
                'retrieval': 'exact_batched_cosine',
                'similarity_batch_size': similarity_batch_size,
                'saved_top_k': min(saved_top_k, len(self.images)),
            }
        )
        if semantic_summaries:
            total_judged = sum(summary['judged_results'] for summary in semantic_summaries)
            total_high = sum(summary['highly_relevant'] for summary in semantic_summaries)
            total_close = sum(summary['semantically_close'] for summary in semantic_summaries)
            total_irrelevant = sum(summary['irrelevant'] for summary in semantic_summaries)
            mean_grades = [summary['mean_grade'] for summary in semantic_summaries if summary['mean_grade'] is not None]
            metrics.update(
                {
                    'semantic_judge_enabled': True,
                    'semantic_judged_results': total_judged,
                    'semantic_highly_relevant': total_high,
                    'semantic_semantically_close': total_close,
                    'semantic_irrelevant': total_irrelevant,
                    'semantic_highly_relevant_rate': total_high / total_judged if total_judged else None,
                    'semantic_semantically_close_rate': total_close / total_judged if total_judged else None,
                    'semantic_irrelevant_rate': total_irrelevant / total_judged if total_judged else None,
                    'semantic_mean_grade': sum(mean_grades) / len(mean_grades) if mean_grades else None,
                    'semantic_ndcg_at_k': sum(semantic_ndcgs) / len(semantic_ndcgs) if semantic_ndcgs else None,
                }
            )
        else:
            metrics.update(
                {
                    'semantic_judge_enabled': False,
                    'semantic_judged_results': 0,
                    'semantic_highly_relevant': 0,
                    'semantic_semantically_close': 0,
                    'semantic_irrelevant': 0,
                    'semantic_highly_relevant_rate': None,
                    'semantic_semantically_close_rate': None,
                    'semantic_irrelevant_rate': None,
                    'semantic_mean_grade': None,
                    'semantic_ndcg_at_k': None,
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
