from __future__ import annotations

import json
import webbrowser
from pathlib import Path
from threading import Timer

import uvicorn
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from multimodal_rag_failure_atlas.experiment import ImageSearch
from multimodal_rag_failure_atlas.judge import SemanticJudge, semantic_ndcg, summarize_judgments


STATIC_DIRECTORY = Path(__file__).with_name('static')
BENCHMARK_OUTPUT_DIRECTORY = Path('outputs/phase2')
BENCHMARK_REPORT_PATH = BENCHMARK_OUTPUT_DIRECTORY / 'report.html'
BENCHMARK_SUMMARY_PATH = BENCHMARK_OUTPUT_DIRECTORY / 'summary.json'
BENCHMARK_IMAGE_DIRECTORY = BENCHMARK_OUTPUT_DIRECTORY / 'images'


def _build_result_payload(
    result: dict[str, object],
    *,
    rank: int,
    include_semantic: bool,
) -> dict[str, object]:
    payload = {
        'rank': rank,
        'image_id': result['image_id'],
        'file_name': result['file_name'],
        'image_url': f"/images/{result['file_name']}",
        'similarity': result['score'],
        'primary_caption': result['captions'][0] if result['captions'] else None,
        'captions': result['captions'],
        'semantic_grade': None,
        'semantic_label': None,
        'semantic_reason': None,
    }
    if include_semantic:
        payload['semantic_grade'] = result.get('semantic_grade')
        payload['semantic_label'] = result.get('semantic_label')
        payload['semantic_reason'] = result.get('semantic_reason')
    return payload


def _search_results(engine: ImageSearch, caption: str, top_k: int) -> list[dict[str, object]]:
    return [
        _build_result_payload(result, rank=rank, include_semantic=False)
        for rank, result in enumerate(engine.search(caption, top_k=top_k), start=1)
    ]


def _raw_search_results(engine: ImageSearch, caption: str, top_k: int) -> list[dict[str, object]]:
    return [
        {
            **result,
            'rank': rank,
        }
        for rank, result in enumerate(engine.search(caption, top_k=top_k), start=1)
    ]


def _judge_results(
    semantic_judge: SemanticJudge | None,
    caption: str,
    results: list[dict[str, object]],
) -> tuple[list[dict[str, object]], str | None]:
    if semantic_judge is None:
        return results, None

    try:
        judged_results = semantic_judge.judge(caption, results)
    except Exception as error:  # pragma: no cover - depends on API/runtime
        return results, str(error)

    return judged_results, None


def _summarize_results(results: list[dict[str, object]]) -> dict[str, object] | None:
    summary = summarize_judgments(results)
    summary['ndcg_at_k'] = semantic_ndcg(results)
    return summary


def _load_benchmark_summary() -> dict[str, object] | None:
    if not BENCHMARK_SUMMARY_PATH.exists():
        return None
    return json.loads(BENCHMARK_SUMMARY_PATH.read_text(encoding='utf-8'))


def _benchmark_status_payload() -> dict[str, object]:
    summary = _load_benchmark_summary()
    return {
        'available': BENCHMARK_REPORT_PATH.exists(),
        'report_url': '/benchmark/report',
        'summary': summary,
        'output_directory': str(BENCHMARK_OUTPUT_DIRECTORY),
    }


def create_app(
    engine: ImageSearch,
    *,
    default_top_k: int = 5,
    semantic_judge: SemanticJudge | None = None,
) -> FastAPI:
    app = FastAPI(title='Multimodal Semantic Image Search')
    image_by_name = {
        str(image['file_name']): Path(str(image['path']))
        for image in engine.images
    }

    @app.get('/api/config')
    def config() -> dict[str, object]:
        return {
            'default_top_k': min(default_top_k, len(engine.images)),
            'maximum_top_k': min(20, len(engine.images)),
            'indexed_images': len(engine.images),
            'model': engine.model_name,
            'seed': engine.seed,
            'judge_enabled': semantic_judge is not None,
            'judge_model': getattr(semantic_judge, 'model', None),
        }

    @app.get('/api/search')
    def search(
        caption: str = Query(min_length=1),
        top_k: int = Query(default=default_top_k, ge=1, le=20),
    ) -> dict[str, object]:
        payload_results = _search_results(engine, caption, top_k)
        return {
            'query': caption,
            'results': payload_results,
            'semantic_summary': None,
            'judge': {
                'enabled': semantic_judge is not None,
                'model': getattr(semantic_judge, 'model', None),
                'error': None,
            },
        }

    @app.get('/api/judge')
    def judge(
        caption: str = Query(min_length=1),
        top_k: int = Query(default=default_top_k, ge=1, le=20),
    ) -> dict[str, object]:
        raw_results = _raw_search_results(engine, caption, top_k)
        judged_results, judge_error = _judge_results(semantic_judge, caption, raw_results)
        payload_results = [
            _build_result_payload(result, rank=int(result['rank']), include_semantic=True)
            for result in judged_results
        ]
        semantic_summary = _summarize_results(payload_results) if judge_error is None and semantic_judge is not None else None
        return {
            'query': caption,
            'results': payload_results,
            'semantic_summary': semantic_summary,
            'judge': {
                'enabled': semantic_judge is not None,
                'model': getattr(semantic_judge, 'model', None),
                'error': judge_error,
            },
        }

    @app.get('/api/benchmark/status')
    def benchmark_status() -> dict[str, object]:
        return _benchmark_status_payload()

    @app.get('/benchmark/report')
    def benchmark_report() -> FileResponse:
        if not BENCHMARK_REPORT_PATH.exists():
            raise HTTPException(status_code=404, detail='Benchmark report not found')
        return FileResponse(BENCHMARK_REPORT_PATH)

    @app.get('/benchmark/images/{file_name}')
    def benchmark_image(file_name: str) -> FileResponse:
        path = BENCHMARK_IMAGE_DIRECTORY / file_name
        if not path.exists():
            raise HTTPException(status_code=404, detail='Benchmark image not found')
        return FileResponse(path)

    @app.get('/images/{file_name}')
    def image(file_name: str) -> FileResponse:
        path = image_by_name.get(file_name)
        if path is None:
            raise HTTPException(status_code=404, detail='Image not found')
        return FileResponse(path)

    app.mount('/', StaticFiles(directory=STATIC_DIRECTORY, html=True), name='frontend')
    return app


def launch_web(
    engine: ImageSearch,
    *,
    default_top_k: int = 5,
    host: str = '127.0.0.1',
    port: int = 7860,
    semantic_judge: SemanticJudge | None = None,
) -> None:
    app = create_app(
        engine,
        default_top_k=default_top_k,
        semantic_judge=semantic_judge,
    )
    browser_timer = Timer(1, lambda: webbrowser.open(f'http://{host}:{port}'))
    browser_timer.daemon = True
    browser_timer.start()
    uvicorn.run(app, host=host, port=port)
