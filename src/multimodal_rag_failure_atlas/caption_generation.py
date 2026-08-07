from __future__ import annotations

import html
import hashlib
import json
import os
import time
from pathlib import Path
from typing import TYPE_CHECKING, Callable

import numpy as np
import torch

from multimodal_rag_failure_atlas.judge import GenerationJudgment

if TYPE_CHECKING:
    from multimodal_rag_failure_atlas.comparison_web import SavedIndexComparison


CAPTION_INDEX_FAMILIES = ('flat', 'ivf-flat', 'pq', 'opq', 'ivf-pq')
CAPTION_INDEX_NLIST = 128
CAPTION_INDEX_M = 32
CAPTION_INDEX_NBITS = 6
GENERATION_MODEL = 'runwayml/stable-diffusion-v1-5'
DEFAULT_CAPTION_INDEX_DIRECTORY = Path('outputs/phase4/caption-indexes')


def _import_faiss() -> object:
    try:
        import faiss
    except ModuleNotFoundError as error:  # pragma: no cover - environment dependent
        raise RuntimeError('FAISS is required for caption generation retrieval') from error
    return faiss


def _primary_caption_records(comparison: SavedIndexComparison) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for row in comparison.bundles['flat'].items.itertuples(index=False):
        captions = [] if row.captions is None else list(row.captions)
        if not captions:
            continue
        records.append(
            {
                'caption_id': f'image-{int(row.image_id)}',
                'image_id': int(row.image_id),
                'text': str(captions[0]),
                'file_name': str(row.file_name),
                'path': str(row.path),
            }
        )
    if not records:
        raise ValueError('the index metadata contains no primary captions')
    return records


def _records_fingerprint(records: list[dict[str, object]]) -> str:
    payload = json.dumps(records, sort_keys=True, separators=(',', ':'))
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()


class CaptionIndexSuite:
    def __init__(
        self,
        records: list[dict[str, object]],
        text_encoder: Callable[[str], np.ndarray],
        indexes: dict[str, object] | None = None,
    ) -> None:
        self.records = records
        self.text_encoder = text_encoder
        self.indexes = indexes
        if self.indexes is None:
            self.embeddings = np.vstack(
                [text_encoder(str(record['text'])) for record in records]
            ).astype(np.float32, copy=False)
            self.indexes = self._build_indexes()

    @classmethod
    def from_comparison(
        cls,
        comparison: SavedIndexComparison,
        cache_directory: str | Path = DEFAULT_CAPTION_INDEX_DIRECTORY,
    ) -> 'CaptionIndexSuite':
        records = _primary_caption_records(comparison)
        cache_directory = Path(cache_directory)
        try:
            suite = cls.load(
                cache_directory,
                comparison._text_encoder,
                expected_model=comparison.model_name,
                expected_fingerprint=_records_fingerprint(records),
            )
            print(f'Loaded caption indexes from {cache_directory}', flush=True)
            return suite
        except (FileNotFoundError, ValueError, RuntimeError) as error:
            print(f'Caption-index cache unavailable; rebuilding ({error})', flush=True)
        print(f'Building caption indexes for {len(records)} image captions...', flush=True)
        suite = cls(records, comparison._text_encoder)
        suite.save(cache_directory, embedding_model=comparison.model_name)
        print('Caption indexes ready: flat, ivf-flat, pq, opq, ivf-pq', flush=True)
        return suite

    @classmethod
    def load(
        cls,
        directory: str | Path,
        text_encoder: Callable[[str], np.ndarray],
        *,
        expected_model: str,
        expected_fingerprint: str,
    ) -> 'CaptionIndexSuite':
        faiss = _import_faiss()
        directory = Path(directory)
        manifest = json.loads((directory / 'metadata.json').read_text(encoding='utf-8'))
        if manifest.get('embedding_model') != expected_model:
            raise ValueError('caption-index cache uses a different embedding model')
        if manifest.get('records_fingerprint') != expected_fingerprint:
            raise ValueError('caption-index cache uses different caption metadata')
        indexes = {
            family: faiss.read_index(str(directory / f'{family}.faiss'))
            for family in CAPTION_INDEX_FAMILIES
        }
        return cls(manifest['records'], text_encoder, indexes=indexes)

    def save(self, directory: str | Path, *, embedding_model: str) -> None:
        faiss = _import_faiss()
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        for family in CAPTION_INDEX_FAMILIES:
            faiss.write_index(self.indexes[family], str(directory / f'{family}.faiss'))
        (directory / 'metadata.json').write_text(
            json.dumps(
                {
                    'embedding_model': embedding_model,
                    'records_fingerprint': _records_fingerprint(self.records),
                    'records': self.records,
                },
                indent=2,
            ),
            encoding='utf-8',
        )

    def _build_indexes(self) -> dict[str, object]:
        faiss = _import_faiss()
        dimension = int(self.embeddings.shape[1])
        indexes: dict[str, object] = {'flat': faiss.IndexFlatIP(dimension)}
        factory_strings = {
            'ivf-flat': f'IVF{CAPTION_INDEX_NLIST},Flat',
            'pq': f'PQ{CAPTION_INDEX_M}x{CAPTION_INDEX_NBITS}',
            'opq': f'OPQ{CAPTION_INDEX_M}_{dimension},PQ{CAPTION_INDEX_M}x{CAPTION_INDEX_NBITS}',
            'ivf-pq': f'IVF{CAPTION_INDEX_NLIST},PQ{CAPTION_INDEX_M}x{CAPTION_INDEX_NBITS}',
        }
        for family, factory in factory_strings.items():
            print(f'  training caption index: {family} ({factory})', flush=True)
            index = faiss.index_factory(
                dimension,
                factory,
                getattr(faiss, 'METRIC_INNER_PRODUCT', 0),
            )
            index.train(self.embeddings)
            if hasattr(index, 'nprobe'):
                index.nprobe = 32
            indexes[family] = index
        for index in indexes.values():
            index.add(self.embeddings)
        return indexes

    def search(self, query: str, *, top_k: int = 5) -> list[dict[str, object]]:
        if top_k <= 0:
            raise ValueError('top_k must be positive')
        query_vector = self.text_encoder(query).astype(np.float32, copy=False)
        if query_vector.ndim == 1:
            query_vector = query_vector.reshape(1, -1)
        runs: list[dict[str, object]] = []
        for family in CAPTION_INDEX_FAMILIES:
            start = time.perf_counter()
            scores, rows = self.indexes[family].search(query_vector, top_k)
            latency_ms = (time.perf_counter() - start) * 1000
            results = []
            for rank, (score, row_index) in enumerate(
                zip(scores[0], rows[0], strict=True), start=1
            ):
                if int(row_index) < 0:
                    continue
                record = self.records[int(row_index)]
                results.append(
                    {
                        **record,
                        'rank': rank,
                        'similarity': float(score),
                    }
                )
            runs.append(
                {
                    'index_family': family,
                    'latency_ms': latency_ms,
                    'results': results,
                }
            )
        return runs


def build_generation_prompt(query: str, results: list[dict[str, object]]) -> str:
    captions = '\n'.join(
        f"{index}. {result['text']}"
        for index, result in enumerate(results, start=1)
    )
    return (
        'Create an image matching this query:\n\n'
        f'{query}\n\n'
        'Related visual descriptions retrieved from the caption index:\n'
        f'{captions}\n\n'
        'Use the descriptions as supporting context. '
        'Prioritize the original query when descriptions conflict. '
        'Do not add unrelated objects, actions, or attributes.'
    )


class LocalImageGenerator:
    def __init__(
        self,
        *,
        model_id: str = GENERATION_MODEL,
        device: str = 'auto',
        steps: int = 20,
        guidance_scale: float = 7.5,
    ) -> None:
        self.model_id = model_id
        self.steps = steps
        self.guidance_scale = guidance_scale
        if device == 'auto':
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.device = torch.device(device)
        self._pipeline = None

    def _load(self) -> object:
        if self._pipeline is not None:
            return self._pipeline
        try:
            from diffusers import StableDiffusionPipeline, StableDiffusionXLPipeline
        except ImportError as error:  # pragma: no cover - dependency dependent
            raise RuntimeError('diffusers is required for local image generation') from error
        dtype = torch.float16 if self.device.type == 'cuda' else torch.float32
        print(
            f'Loading diffusion model {self.model_id} on {self.device} '
            f'(dtype={dtype})...',
            flush=True,
        )
        load_start = time.perf_counter()
        pipeline_class = (
            StableDiffusionXLPipeline
            if 'stable-diffusion-xl' in self.model_id.lower()
            else StableDiffusionPipeline
        )
        try:
            pipeline = pipeline_class.from_pretrained(
                self.model_id,
                torch_dtype=dtype,
                use_safetensors=True,
            )
        except Exception as error:  # pragma: no cover - model/runtime dependent
            print(f'Failed while loading diffusion model: {error!r}', flush=True)
            raise
        if self.device.type == 'cuda':
            pipeline.enable_model_cpu_offload()
            pipeline.enable_vae_slicing()
            pipeline.enable_attention_slicing()
        else:
            pipeline.to(self.device)
        self._pipeline = pipeline
        print(
            f'Diffusion model ready in {time.perf_counter() - load_start:.1f}s',
            flush=True,
        )
        return pipeline

    def generate(self, prompt: str, *, seed: int, output_path: Path) -> float:
        pipeline = self._load()
        generator_device = self.device.type
        generator = torch.Generator(device=generator_device).manual_seed(seed)
        print(
            f'  diffusion start: steps={self.steps}, seed={seed}, output={output_path}',
            flush=True,
        )
        start = time.perf_counter()
        result = pipeline(
            prompt,
            height=512,
            width=512,
            num_inference_steps=self.steps,
            guidance_scale=self.guidance_scale,
            generator=generator,
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        result.images[0].save(output_path)
        latency_ms = (time.perf_counter() - start) * 1000
        print(f'  diffusion done: {latency_ms / 1000:.1f}s', flush=True)
        return latency_ms


def _load_queries(path: str | Path, limit: int | None) -> list[dict[str, str]]:
    payload = json.loads(Path(path).read_text(encoding='utf-8'))
    queries = payload.get('queries', payload) if isinstance(payload, dict) else payload
    selected = [
        {'id': str(item.get('id', index)), 'query': str(item.get('query', item.get('text', '')))}
        for index, item in enumerate(queries)
        if item.get('query', item.get('text'))
    ]
    return selected[:limit] if limit else selected


def _judge_generated_image(
    judge: object | None,
    query: str,
    image_path: Path,
) -> dict[str, object] | None:
    if judge is None:
        return None
    method = getattr(judge, 'judge_generated_image', None)
    if not callable(method):
        raise RuntimeError('configured judge does not support generated-image judgments')
    return GenerationJudgment.model_validate(method(query, image_path)).model_dump()


def run_generation_benchmark(
    *,
    comparison: SavedIndexComparison,
    queries_path: str | Path,
    output_directory: str | Path,
    top_k: int = 5,
    limit: int | None = 20,
    seed: int = 17,
    generator: LocalImageGenerator | None = None,
    judge: object | None = None,
    suite: CaptionIndexSuite | None = None,
) -> dict[str, object]:
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    suite = suite or CaptionIndexSuite.from_comparison(comparison)
    generator = generator or LocalImageGenerator()
    queries = _load_queries(queries_path, limit)
    records: list[dict[str, object]] = []
    for query_index, item in enumerate(queries):
        runs = suite.search(item['query'], top_k=top_k)
        for run in runs:
            prompt = build_generation_prompt(item['query'], run['results'])
            image_path = output_directory / 'images' / item['id'] / f"{run['index_family']}.png"
            print(f"Generating {query_index + 1}/{len(queries)} {run['index_family']}", flush=True)
            try:
                latency_ms = generator.generate(
                    prompt,
                    seed=seed + query_index,
                    output_path=image_path,
                )
                judgment = _judge_generated_image(judge, item['query'], image_path)
                error = None
            except Exception as exception:  # pragma: no cover - model/API dependent
                latency_ms = None
                judgment = None
                error = str(exception)
            records.append(
                {
                    'query_id': item['id'],
                    'query': item['query'],
                    'index_family': run['index_family'],
                    'retrieved_captions': run['results'],
                    'prompt': prompt,
                    'image_path': str(image_path),
                    'seed': seed + query_index,
                    'generation_latency_ms': latency_ms,
                    'judgment': judgment,
                    'error': error,
                }
            )
    results_path = output_directory / 'results.json'
    results_path.write_text(json.dumps(records, indent=2), encoding='utf-8')
    report_path = output_directory / 'report.html'
    report_path.write_text(_render_report(records, output_directory), encoding='utf-8')
    return {
        'query_count': len(queries),
        'result_count': len(records),
        'results_path': str(results_path),
        'report_path': str(report_path),
    }


def generate_query(
    *,
    comparison: SavedIndexComparison,
    query: str,
    output_directory: str | Path,
    top_k: int = 5,
    seed: int = 17,
    generator: LocalImageGenerator | None = None,
    judge: object | None = None,
    suite: CaptionIndexSuite | None = None,
) -> list[dict[str, object]]:
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    suite = suite or CaptionIndexSuite.from_comparison(comparison)
    generator = generator or LocalImageGenerator()
    records: list[dict[str, object]] = []
    runs = suite.search(query, top_k=top_k)
    print(
        f'Generation request: query={query!r}, top_k={top_k}, '
        f'indexes={len(runs)}',
        flush=True,
    )
    for index, run in enumerate(runs, start=1):
        prompt = build_generation_prompt(query, run['results'])
        image_path = output_directory / f"{run['index_family']}.png"
        print(
            f'[{index}/{len(runs)}] {run["index_family"]}: '
            f'{len(run["results"])} captions retrieved',
            flush=True,
        )
        try:
            latency_ms = generator.generate(prompt, seed=seed, output_path=image_path)
            print(f'  {run["index_family"]}: generation saved', flush=True)
            if judge is not None:
                print(f'  {run["index_family"]}: VLM judge start', flush=True)
            judgment = _judge_generated_image(judge, query, image_path)
            if judge is not None:
                print(f'  {run["index_family"]}: VLM judge done', flush=True)
            error = None
        except Exception as exception:  # pragma: no cover - model/API dependent
            latency_ms = None
            judgment = None
            error = str(exception)
            print(f'  {run["index_family"]}: failed: {error}', flush=True)
        records.append(
            {
                'query_id': 'interactive',
                'query': query,
                'index_family': run['index_family'],
                'retrieved_captions': run['results'],
                'prompt': prompt,
                'image_path': str(image_path),
                'seed': seed,
                'generation_latency_ms': latency_ms,
                'judgment': judgment,
                'error': error,
            }
        )
    return records


def _render_report(records: list[dict[str, object]], output_directory: Path) -> str:
    cards = []
    for record in records:
        judgment = record.get('judgment') or {}
        image_path = Path(str(record['image_path']))
        try:
            image_src = image_path.relative_to(output_directory).as_posix()
        except ValueError:
            image_src = image_path.as_posix()
        cards.append(
            '<article class="generation-card">'
            f"<h2>{html.escape(str(record['index_family']))}</h2>"
            f"<p><strong>{html.escape(str(record['query']))}</strong></p>"
            f"<img src='{html.escape(image_src)}' alt='generated image'>"
            f"<p>Query fidelity: {html.escape(str(judgment.get('query_fidelity', 'Not judged')))}</p>"
            f"<p>{html.escape(str(judgment.get('overall_reason', record.get('error', ''))))}</p>"
            '</article>'
        )
    return (
        '<!doctype html><html><head><meta charset="utf-8">'
        '<title>Caption-index generation report</title>'
        '<style>body{font-family:Arial;margin:2rem}.generation-grid{display:grid;grid-template-columns:repeat(5,1fr);gap:1rem}.generation-card{border:1px solid #ddd;padding:1rem}.generation-card img{width:100%}</style>'
        '</head><body><h1>Caption-index generation report</h1>'
        f'<main class="generation-grid">{"".join(cards)}</main></body></html>'
    )
