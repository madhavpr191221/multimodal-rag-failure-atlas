from __future__ import annotations

import asyncio
import json
import time
import webbrowser
from pathlib import Path
from threading import Timer
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as functional
import uvicorn
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from torch import Tensor

from multimodal_rag_failure_atlas.experiment import (
    DEFAULT_MODEL,
    _feature_tensor,
    _hugging_face_token,
)
from multimodal_rag_failure_atlas.index_benchmark import DEFAULT_INDEX_FAMILIES
from multimodal_rag_failure_atlas.indexing.faiss_bundles import (
    load_index_bundle,
    search_index_bundle,
)
from multimodal_rag_failure_atlas.judge import (
    SemanticJudge,
    semantic_ndcg,
    summarize_judgments,
)
from multimodal_rag_failure_atlas.scaled_evaluation import DEFAULT_BUILD_SUMMARY


STATIC_DIRECTORY = Path(__file__).with_name('comparison_static')
DEFAULT_EVALUATION_REPORT = Path(
    'outputs/phase3/scaled-retrieval-evaluation/q100/report.html'
)


class SavedIndexComparison:
    def __init__(
        self,
        *,
        build_summary_path: str | Path = DEFAULT_BUILD_SUMMARY,
        model_name: str = DEFAULT_MODEL,
        device: str = 'auto',
        text_encoder: Callable[[str], np.ndarray] | None = None,
    ) -> None:
        build_summary = json.loads(
            Path(build_summary_path).read_text(encoding='utf-8')
        )
        self.build_metrics = {
            str(index['index_family']): index
            for index in build_summary['indexes']
        }
        missing = set(DEFAULT_INDEX_FAMILIES) - set(self.build_metrics)
        if missing:
            raise ValueError(f'build summary is missing indexes: {sorted(missing)}')

        self.index_families = list(DEFAULT_INDEX_FAMILIES)
        self.bundles = {
            family: load_index_bundle(
                self.build_metrics[family]['bundle_directory']
            )
            for family in self.index_families
        }
        expected_model = str(self.bundles['flat'].manifest['embedding_model'])
        if model_name != expected_model:
            raise ValueError(
                f'text model {model_name!r} does not match index model '
                f'{expected_model!r}'
            )

        self.model_name = model_name
        self.indexed_images = len(self.bundles['flat'].items)
        self.image_by_name = {
            str(row.file_name): Path(str(row.path))
            for row in self.bundles['flat'].items.itertuples(index=False)
        }
        self._text_encoder = text_encoder or self._load_text_encoder(device)
        self._warmed = False

    def _load_text_encoder(self, device: str) -> Callable[[str], np.ndarray]:
        if device == 'auto':
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        torch_device = torch.device(device)
        from transformers import AutoModel, AutoProcessor

        token = _hugging_face_token()
        processor = AutoProcessor.from_pretrained(self.model_name, token=token)
        model = AutoModel.from_pretrained(self.model_name, token=token).to(
            torch_device
        )
        model.eval()

        def encode(caption: str) -> np.ndarray:
            inputs = processor(
                text=[caption],
                padding=True,
                truncation=True,
                return_tensors='pt',
            )
            tensor_inputs = {
                name: value.to(torch_device)
                for name, value in inputs.items()
                if isinstance(value, Tensor)
            }
            with torch.inference_mode():
                output = model.get_text_features(**tensor_inputs)
            vector = functional.normalize(
                _feature_tensor(output).float(), dim=-1
            )
            return vector.cpu().numpy().astype(np.float32, copy=False)

        return encode

    def configuration(self) -> list[dict[str, object]]:
        return [
            {
                'index_family': family,
                'backend': self.build_metrics[family]['backend'],
                'index_size_mib': self.build_metrics[family]['index_size_mib'],
                'bytes_per_vector': self.build_metrics[family]['bytes_per_vector'],
                'compression_ratio_vs_flat': self.build_metrics[family][
                    'compression_ratio_vs_flat'
                ],
                'build_time_seconds': self.build_metrics[family][
                    'concurrent_build_time_seconds'
                ],
            }
            for family in self.index_families
        ]

    def search(self, caption: str, *, top_k: int = 5) -> list[dict[str, object]]:
        query_vector = self._text_encoder(caption)
        if not self._warmed:
            for family in self.index_families:
                search_index_bundle(
                    self.bundles[family], query_vector, top_k=top_k
                )
            self._warmed = True

        runs: list[dict[str, object]] = []
        for family in self.index_families:
            start_time = time.perf_counter()
            results = search_index_bundle(
                self.bundles[family], query_vector, top_k=top_k
            )
            latency_ms = (time.perf_counter() - start_time) * 1000
            ranked_results = [
                {**result, 'rank': rank}
                for rank, result in enumerate(results, start=1)
            ]
            runs.append(
                {
                    'index_family': family,
                    'latency_ms': latency_ms,
                    'index': next(
                        item
                        for item in self.configuration()
                        if item['index_family'] == family
                    ),
                    'results': ranked_results,
                }
            )
        return runs


def _result_payload(result: dict[str, object]) -> dict[str, object]:
    captions = [str(caption) for caption in result.get('captions', [])]
    return {
        'rank': int(result['rank']),
        'image_id': int(result['image_id']),
        'file_name': str(result['file_name']),
        'image_url': f"/comparison/images/{result['file_name']}",
        'similarity': float(result['score']),
        'primary_caption': captions[0] if captions else None,
        'captions': captions,
        'semantic_grade': result.get('semantic_grade'),
        'semantic_label': result.get('semantic_label'),
        'semantic_reason': result.get('semantic_reason'),
    }


def _run_payload(run: dict[str, object]) -> dict[str, object]:
    results = list(run['results'])
    return {
        'index_family': run['index_family'],
        'latency_ms': run['latency_ms'],
        'index': run['index'],
        'results': [_result_payload(result) for result in results],
        'semantic_summary': None,
    }


def _semantic_summary(results: list[dict[str, object]]) -> dict[str, object]:
    summary = summarize_judgments(results)
    judged_count = int(summary['judged_results'])
    relevant_count = int(summary['highly_relevant']) + int(
        summary['semantically_close']
    )
    summary.update(
        {
            'relevant': relevant_count,
            'precision_at_k': (
                relevant_count / judged_count if judged_count else None
            ),
            'highly_relevant_precision_at_k': (
                int(summary['highly_relevant']) / judged_count
                if judged_count
                else None
            ),
            'hit_at_k': relevant_count > 0 if judged_count else None,
            'ndcg_at_k': semantic_ndcg(results),
        }
    )
    return summary


async def _judge_runs(
    caption: str,
    runs: list[dict[str, object]],
    semantic_judge: SemanticJudge,
    cache: dict[tuple[str, int, str], dict[str, object]],
    *,
    concurrency: int = 10,
) -> list[str]:
    unique_results: dict[int, dict[str, object]] = {}
    for run in runs:
        for result in run['results']:
            unique_results.setdefault(int(result['image_id']), result)

    model = str(getattr(semantic_judge, 'model', 'unknown'))
    semaphore = asyncio.Semaphore(concurrency)
    errors: list[str] = []

    async def judge_one(image_id: int, result: dict[str, object]) -> None:
        key = (caption, image_id, model)
        if key in cache:
            return
        try:
            async with semaphore:
                judge_async = getattr(semantic_judge, 'judge_async', None)
                if callable(judge_async):
                    judged = await judge_async(caption, [{**result, 'rank': 1}])
                else:
                    judged = await asyncio.to_thread(
                        semantic_judge.judge,
                        caption,
                        [{**result, 'rank': 1}],
                    )
            if len(judged) != 1:
                raise RuntimeError('judge returned the wrong number of results')
            cache[key] = {
                'semantic_grade': judged[0].get('semantic_grade'),
                'semantic_label': judged[0].get('semantic_label'),
                'semantic_reason': judged[0].get('semantic_reason'),
            }
        except Exception as error:  # pragma: no cover - external API behavior
            errors.append(f'{image_id}: {error}')

    await asyncio.gather(
        *(
            judge_one(image_id, result)
            for image_id, result in unique_results.items()
        )
    )

    for run in runs:
        for result in run['results']:
            judgment = cache.get((caption, int(result['image_id']), model))
            if judgment:
                result.update(judgment)
    return errors


def create_comparison_app(
    engine: SavedIndexComparison,
    *,
    default_top_k: int = 5,
    semantic_judge: SemanticJudge | None = None,
    evaluation_report_path: str | Path = DEFAULT_EVALUATION_REPORT,
) -> FastAPI:
    app = FastAPI(title='FAISS Retrieval Comparison')
    judgment_cache: dict[tuple[str, int, str], dict[str, object]] = {}
    evaluation_report_path = Path(evaluation_report_path)

    @app.get('/api/comparison/config')
    def config() -> dict[str, object]:
        return {
            'default_top_k': min(default_top_k, engine.indexed_images),
            'maximum_top_k': min(10, engine.indexed_images),
            'indexed_images': engine.indexed_images,
            'model': engine.model_name,
            'indexes': engine.configuration(),
            'judge_enabled': semantic_judge is not None,
            'judge_model': getattr(semantic_judge, 'model', None),
            'evaluation_report_available': evaluation_report_path.exists(),
            'evaluation_report_url': '/comparison/evaluation-report',
        }

    @app.get('/api/comparison/search')
    def search(
        caption: str = Query(min_length=1),
        top_k: int = Query(default=default_top_k, ge=1, le=10),
    ) -> dict[str, object]:
        runs = engine.search(caption, top_k=top_k)
        return {
            'query': caption,
            'runs': [_run_payload(run) for run in runs],
            'judge': {
                'enabled': semantic_judge is not None,
                'model': getattr(semantic_judge, 'model', None),
                'error_count': 0,
            },
        }

    @app.get('/api/comparison/judge')
    async def judge(
        caption: str = Query(min_length=1),
        top_k: int = Query(default=default_top_k, ge=1, le=10),
    ) -> dict[str, object]:
        runs = engine.search(caption, top_k=top_k)
        errors: list[str] = []
        if semantic_judge is not None:
            errors = await _judge_runs(
                caption,
                runs,
                semantic_judge,
                judgment_cache,
            )

        payload_runs = []
        for run in runs:
            payload = _run_payload(run)
            if semantic_judge is not None:
                payload['semantic_summary'] = _semantic_summary(run['results'])
            payload_runs.append(payload)
        return {
            'query': caption,
            'runs': payload_runs,
            'judge': {
                'enabled': semantic_judge is not None,
                'model': getattr(semantic_judge, 'model', None),
                'error_count': len(errors),
                'errors': errors,
            },
        }

    @app.get('/comparison/images/{file_name}')
    def image(file_name: str) -> FileResponse:
        path = engine.image_by_name.get(file_name)
        if path is None or not path.exists():
            raise HTTPException(status_code=404, detail='Image not found')
        return FileResponse(path)

    @app.get('/comparison/evaluation-report')
    def evaluation_report() -> FileResponse:
        if not evaluation_report_path.exists():
            raise HTTPException(
                status_code=404, detail='Q100 evaluation report not found'
            )
        return FileResponse(evaluation_report_path)

    app.mount(
        '/', StaticFiles(directory=STATIC_DIRECTORY, html=True), name='comparison-ui'
    )
    return app


def launch_comparison_web(
    *,
    build_summary_path: str | Path = DEFAULT_BUILD_SUMMARY,
    default_top_k: int = 5,
    host: str = '127.0.0.1',
    port: int = 7860,
    semantic_judge: SemanticJudge | None = None,
    model_name: str = DEFAULT_MODEL,
    device: str = 'auto',
) -> None:
    engine = SavedIndexComparison(
        build_summary_path=build_summary_path,
        model_name=model_name,
        device=device,
    )
    app = create_comparison_app(
        engine,
        default_top_k=default_top_k,
        semantic_judge=semantic_judge,
    )
    browser_timer = Timer(1, lambda: webbrowser.open(f'http://{host}:{port}'))
    browser_timer.daemon = True
    browser_timer.start()
    uvicorn.run(app, host=host, port=port)
