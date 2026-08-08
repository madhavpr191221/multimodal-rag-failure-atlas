from __future__ import annotations

import asyncio
import hashlib
import io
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
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from torch import Tensor

from multimodal_rag_failure_atlas.caption_generation import (
    GENERATION_MODEL,
    CaptionIndexSuite,
    LocalImageGenerator,
    generate_query,
)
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
DEFAULT_FAILURE_OUTPUT = Path('outputs/phase3/failure-atlas-q1000')
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
SUPPORTED_IMAGE_TYPES = {'image/jpeg', 'image/png', 'image/webp'}


class FailureAtlasStore:
    def __init__(self, output_directory: str | Path) -> None:
        self.output_directory = Path(output_directory)
        self.cases_path = self.output_directory / 'cases.json'
        self.summary_path = self.output_directory / 'summary.json'
        self.report_path = self.output_directory / 'report.html'
        self.images_directory = self.output_directory / 'images'

    @property
    def available(self) -> bool:
        return self.cases_path.exists() and self.images_directory.exists()

    def _payload(self) -> dict[str, object]:
        if not self.available:
            return {'configuration': {}, 'comparison_errors': [], 'vlm_cases': []}
        return json.loads(self.cases_path.read_text(encoding='utf-8'))

    def config(self) -> dict[str, object]:
        payload = self._payload()
        cases = list(payload.get('vlm_cases', []))
        comparisons = [case.get('comparison') or {} for case in cases]
        return {
            'available': self.available,
            'query_count': payload.get('configuration', {}).get('query_count', 0),
            'case_count': len(cases),
            'indexes': sorted({str(case.get('index_family')) for case in cases}),
            'mechanical_causes': sorted(
                {str(case.get('mechanical_cause')) for case in cases if case.get('mechanical_cause')}
            ),
            'severities': sorted(
                {str(item.get('severity')) for item in comparisons if item.get('severity')}
            ),
            'grades': sorted(
                {int(item['approximate_grade']) for item in comparisons if item.get('approximate_grade') is not None}
            ),
        }

    def cases(
        self,
        *,
        index_family: str | None = None,
        mechanical_cause: str | None = None,
        severity: str | None = None,
        approximate_grade: int | None = None,
    ) -> list[dict[str, object]]:
        payload = self._payload()
        cases = []
        for case in payload.get('vlm_cases', []):
            comparison = case.get('comparison') or {}
            if index_family and case.get('index_family') != index_family:
                continue
            if mechanical_cause and case.get('mechanical_cause') != mechanical_cause:
                continue
            if severity and comparison.get('severity') != severity:
                continue
            if approximate_grade is not None and comparison.get('approximate_grade') != approximate_grade:
                continue
            flat_result = case['flat_result']
            approximate_result = case['approximate_result']
            cases.append(
                {
                    'case_id': case.get('case_id'),
                    'query': case['query'].get('query'),
                    'index_family': case.get('index_family'),
                    'mechanical_cause': case.get('mechanical_cause'),
                    'flat_image_id': flat_result.get('image_id'),
                    'approximate_image_id': approximate_result.get('image_id'),
                    'flat_image_url': f"/failure-atlas/images/{flat_result['file_name']}",
                    'approximate_image_url': f"/failure-atlas/images/{approximate_result['file_name']}",
                    'flat_similarity': flat_result.get('score'),
                    'approximate_similarity': approximate_result.get('score'),
                    **comparison,
                }
            )
        return cases

    def image_path(self, filename: str) -> Path:
        if Path(filename).name != filename:
            raise HTTPException(status_code=404, detail='Failure image not found')
        path = self.images_directory / filename
        if not path.exists():
            raise HTTPException(status_code=404, detail='Failure image not found')
        return path


class SavedIndexComparison:
    def __init__(
        self,
        *,
        build_summary_path: str | Path = DEFAULT_BUILD_SUMMARY,
        model_name: str = DEFAULT_MODEL,
        device: str = 'auto',
        text_encoder: Callable[[str], np.ndarray] | None = None,
        image_encoder: Callable[[bytes], np.ndarray] | None = None,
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
        self._text_encoder = text_encoder
        self._image_encoder = image_encoder
        if self._text_encoder is None or self._image_encoder is None:
            self._processor, self._model, self._torch_device = self._load_clip_model(
                device
            )
        if self._text_encoder is None:
            self._text_encoder = self._build_text_encoder()
        if self._image_encoder is None:
            self._image_encoder = self._build_image_encoder()
        self._warmed = False

    def _load_clip_model(self, device: str) -> tuple[object, object, torch.device]:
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
        return processor, model, torch_device

    def _build_text_encoder(self) -> Callable[[str], np.ndarray]:
        def encode(caption: str) -> np.ndarray:
            inputs = self._processor(
                text=[caption],
                padding=True,
                truncation=True,
                return_tensors='pt',
            )
            tensor_inputs = {
                name: value.to(self._torch_device)
                for name, value in inputs.items()
                if isinstance(value, Tensor)
            }
            with torch.inference_mode():
                output = self._model.get_text_features(**tensor_inputs)
            vector = functional.normalize(
                _feature_tensor(output).float(), dim=-1
            )
            return vector.cpu().numpy().astype(np.float32, copy=False)

        return encode

    def _build_image_encoder(self) -> Callable[[bytes], np.ndarray]:
        def encode(image_bytes: bytes) -> np.ndarray:
            try:
                image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
            except (UnidentifiedImageError, OSError) as error:
                raise ValueError('uploaded file is not a readable image') from error
            inputs = self._processor(images=image, return_tensors='pt')
            tensor_inputs = {
                name: value.to(self._torch_device)
                for name, value in inputs.items()
                if isinstance(value, Tensor)
            }
            with torch.inference_mode():
                output = self._model.get_image_features(**tensor_inputs)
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

    def _search_vector(
        self,
        query_vector: np.ndarray,
        *,
        top_k: int,
    ) -> list[dict[str, object]]:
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

    def search(self, caption: str, *, top_k: int = 5) -> list[dict[str, object]]:
        return self._search_vector(self._text_encoder(caption), top_k=top_k)

    def search_image(
        self,
        image_bytes: bytes,
        *,
        top_k: int = 5,
    ) -> list[dict[str, object]]:
        return self._search_vector(self._image_encoder(image_bytes), top_k=top_k)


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


async def _read_image_upload(upload: UploadFile) -> bytes:
    if upload.content_type not in SUPPORTED_IMAGE_TYPES:
        raise HTTPException(
            status_code=415,
            detail='upload a JPEG, PNG, or WebP image',
        )
    image_bytes = await upload.read(MAX_UPLOAD_BYTES + 1)
    if len(image_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail='image upload must be 10 MiB or smaller',
        )
    try:
        with Image.open(io.BytesIO(image_bytes)) as image:
            image.verify()
    except (UnidentifiedImageError, OSError) as error:
        raise HTTPException(status_code=400, detail='uploaded file is not a readable image') from error
    return image_bytes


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
            'retrieved_results': len(results),
            'precision_at_k': (
                relevant_count / len(results) if results else None
            ),
            'highly_relevant_precision_at_k': (
                int(summary['highly_relevant']) / len(results)
                if results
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


async def _judge_image_runs(
    query_image: bytes,
    query_mime_type: str,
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

    query_hash = hashlib.sha256(query_image).hexdigest()
    model = str(getattr(semantic_judge, 'model', 'unknown'))
    semaphore = asyncio.Semaphore(concurrency)
    errors: list[str] = []

    async def judge_one(image_id: int, result: dict[str, object]) -> None:
        key = (f'image:{query_hash}', image_id, model)
        if key in cache:
            return
        try:
            async with semaphore:
                judge_image_async = getattr(
                    semantic_judge, 'judge_image_async', None
                )
                if not callable(judge_image_async):
                    raise RuntimeError('judge does not support image queries')
                judged = await judge_image_async(
                    query_image,
                    [{**result, 'rank': 1}],
                    query_mime_type=query_mime_type,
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
        *(judge_one(image_id, result) for image_id, result in unique_results.items())
    )

    for run in runs:
        for result in run['results']:
            judgment = cache.get((f'image:{query_hash}', int(result['image_id']), model))
            if judgment:
                result.update(judgment)
    return errors


def create_comparison_app(
    engine: SavedIndexComparison,
    *,
    default_top_k: int = 5,
    semantic_judge: SemanticJudge | None = None,
    evaluation_report_path: str | Path = DEFAULT_EVALUATION_REPORT,
    failure_output_path: str | Path = DEFAULT_FAILURE_OUTPUT,
    generation_device: str = 'auto',
) -> FastAPI:
    app = FastAPI(title='FAISS Retrieval Comparison')
    judgment_cache: dict[tuple[str, int, str], dict[str, object]] = {}
    evaluation_report_path = Path(evaluation_report_path)
    failure_atlas = FailureAtlasStore(failure_output_path)
    generation_suite: CaptionIndexSuite | None = None
    generation_generator = LocalImageGenerator(
        model_id=GENERATION_MODEL,
        device=generation_device,
    )
    generation_output = Path('outputs/phase4/live-generation')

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
            'failure_atlas_available': failure_atlas.available,
            'failure_atlas_url': '/failure-atlas',
        }

    @app.get('/api/failure-atlas/config')
    def failure_atlas_config() -> dict[str, object]:
        return failure_atlas.config()

    @app.get('/api/failure-atlas/cases')
    def failure_atlas_cases(
        index_family: str | None = None,
        mechanical_cause: str | None = None,
        severity: str | None = None,
        approximate_grade: int | None = Query(default=None, ge=0, le=2),
    ) -> dict[str, object]:
        return {
            'cases': failure_atlas.cases(
                index_family=index_family,
                mechanical_cause=mechanical_cause,
                severity=severity,
                approximate_grade=approximate_grade,
            )
        }

    @app.get('/failure-atlas/images/{filename}')
    def failure_atlas_image(filename: str) -> FileResponse:
        return FileResponse(failure_atlas.image_path(filename))

    @app.get('/failure-atlas/report')
    def failure_atlas_report() -> FileResponse:
        if not failure_atlas.report_path.exists():
            raise HTTPException(status_code=404, detail='Failure atlas report not found')
        return FileResponse(failure_atlas.report_path)

    @app.get('/failure-atlas')
    def failure_atlas_page() -> FileResponse:
        return FileResponse(STATIC_DIRECTORY / 'failure_atlas.html')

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

    @app.post('/api/comparison/generate')
    def generate(
        caption: str = Query(min_length=1),
        top_k: int = Query(default=default_top_k, ge=1, le=10),
        seed: int = Query(default=17),
    ) -> dict[str, object]:
        nonlocal generation_suite
        if generation_suite is None:
            generation_suite = CaptionIndexSuite.from_comparison(engine)
        records = generate_query(
            comparison=engine,
            suite=generation_suite,
            query=caption,
            output_directory=generation_output,
            top_k=top_k,
            seed=seed,
            generator=generation_generator,
            judge=semantic_judge,
        )
        payload = []
        for record in records:
            item = dict(record)
            item['image_url'] = (
                f"/comparison/generated-images/{Path(str(record['image_path'])).name}"
                if not record.get('error')
                else None
            )
            payload.append(item)
        return {
            'query': caption,
            'results': payload,
            'judge': {
                'enabled': semantic_judge is not None,
                'model': getattr(semantic_judge, 'model', None),
            },
        }

    @app.post('/api/comparison/image-search')
    async def image_search(
        image: UploadFile = File(...),
        top_k: int = Query(default=default_top_k, ge=1, le=10),
    ) -> dict[str, object]:
        image_bytes = await _read_image_upload(image)
        runs = engine.search_image(image_bytes, top_k=top_k)
        return {
            'query_type': 'image',
            'runs': [_run_payload(run) for run in runs],
            'judge': {
                'enabled': semantic_judge is not None,
                'model': getattr(semantic_judge, 'model', None),
                'error_count': 0,
            },
        }

    @app.post('/api/comparison/image-judge')
    async def image_judge(
        image: UploadFile = File(...),
        top_k: int = Query(default=default_top_k, ge=1, le=10),
    ) -> dict[str, object]:
        image_bytes = await _read_image_upload(image)
        runs = engine.search_image(image_bytes, top_k=top_k)
        errors: list[str] = []
        if semantic_judge is not None:
            errors = await _judge_image_runs(
                image_bytes,
                str(image.content_type),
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
            'query_type': 'image',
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

    @app.get('/comparison/generated-images/{file_name}')
    def generated_image(file_name: str) -> FileResponse:
        if Path(file_name).name != file_name:
            raise HTTPException(status_code=404, detail='Generated image not found')
        path = generation_output / file_name
        if not path.exists():
            raise HTTPException(status_code=404, detail='Generated image not found')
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
    failure_output_path: str | Path = DEFAULT_FAILURE_OUTPUT,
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
        failure_output_path=failure_output_path,
        generation_device=device,
    )
    browser_timer = Timer(1, lambda: webbrowser.open(f'http://{host}:{port}'))
    browser_timer.daemon = True
    browser_timer.start()
    uvicorn.run(app, host=host, port=port)
