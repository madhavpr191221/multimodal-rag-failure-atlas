from __future__ import annotations

import webbrowser
from pathlib import Path
from threading import Timer

import uvicorn
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from multimodal_rag_failure_atlas.experiment import ImageSearch


STATIC_DIRECTORY = Path(__file__).with_name('static')


def create_app(engine: ImageSearch, *, default_top_k: int = 5) -> FastAPI:
    app = FastAPI(title='Multimodal Image Search')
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
        }

    @app.get('/api/search')
    def search(
        caption: str = Query(min_length=1),
        top_k: int = Query(default=default_top_k, ge=1, le=20),
    ) -> dict[str, object]:
        results = engine.search(caption, top_k=top_k)
        return {
            'query': caption,
            'results': [
                {
                    'rank': rank,
                    'image_id': result['image_id'],
                    'file_name': result['file_name'],
                    'image_url': f"/images/{result['file_name']}",
                    'similarity': result['score'],
                    'primary_caption': result['captions'][0]
                    if result['captions']
                    else None,
                    'captions': result['captions'],
                }
                for rank, result in enumerate(results, start=1)
            ],
        }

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
) -> None:
    app = create_app(engine, default_top_k=default_top_k)
    browser_timer = Timer(1, lambda: webbrowser.open(f'http://{host}:{port}'))
    browser_timer.daemon = True
    browser_timer.start()
    uvicorn.run(app, host=host, port=port)