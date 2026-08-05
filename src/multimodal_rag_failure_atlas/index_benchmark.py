from __future__ import annotations

import asyncio
import hashlib
import json
import shutil
import statistics
import time
from dataclasses import asdict, dataclass
from html import escape
from pathlib import Path
from typing import Any

from multimodal_rag_failure_atlas.benchmarks import HardQuery, load_hard_queries
from multimodal_rag_failure_atlas.experiment import ImageSearch
from multimodal_rag_failure_atlas.indexing.faiss_bundles import (
    Phase2AIndexSpec,
    build_phase2a_index_suite,
    load_index_bundle,
    search_index_bundle,
)
from multimodal_rag_failure_atlas.judge import SemanticJudge, semantic_ndcg

DEFAULT_INDEX_FAMILIES = ('flat', 'ivf-flat', 'pq', 'opq', 'ivf-pq')
DEFAULT_FROZEN_INDEX_CONFIG = Path('configs/indexes/coco_clip_5000_v1.json')


def load_frozen_index_config(path: str | Path) -> dict[str, object]:
    path = Path(path)
    raw = path.read_bytes()
    payload = json.loads(raw.decode('utf-8'))
    if payload.get('status') != 'frozen':
        raise ValueError('index configuration must have status=frozen')
    families = tuple(payload.get('index_families', ()))
    if families != DEFAULT_INDEX_FAMILIES:
        raise ValueError('frozen index families or ordering do not match the benchmark')
    pq = payload['pq']
    expected_centroids = 1 << int(pq['nbits'])
    if int(pq['centroids_per_subquantizer']) != expected_centroids:
        raise ValueError('PQ centroid count must equal 2**nbits')
    expected_code_bytes = (int(pq['m']) * int(pq['nbits']) + 7) // 8
    if int(pq['code_bytes_per_vector']) != expected_code_bytes:
        raise ValueError('PQ code bytes must equal ceil(m * nbits / 8)')
    payload['sha256'] = hashlib.sha256(raw).hexdigest()
    payload['path'] = str(path)
    return payload

@dataclass(frozen=True, slots=True)
class IndexBenchmarkRun:
    output_directory: Path
    results_path: Path
    summary_path: Path
    report_path: Path
    summary: dict[str, dict[str, object]]


def _judge_unique_results(
    query: str,
    results_by_family: dict[str, list[dict[str, object]]],
    semantic_judge: SemanticJudge | None,
    *,
    batch_size: int,
) -> list[str]:
    if semantic_judge is None:
        return []

    unique_results: dict[int, dict[str, object]] = {}
    for results in results_by_family.values():
        for result in results:
            if result.get('semantic_grade') is None:
                unique_results.setdefault(int(result['image_id']), result)

    judgments: dict[int, dict[str, object]] = {}
    errors: list[str] = []

    def judge_batch(batch: list[dict[str, object]]) -> None:
        ranked_batch = [
            {**result, 'rank': rank}
            for rank, result in enumerate(batch, start=1)
        ]
        try:
            judged = semantic_judge.judge(query, ranked_batch)
        except Exception as error:  # pragma: no cover - external API
            if len(batch) == 1:
                errors.append(str(error))
                return
            midpoint = len(batch) // 2
            judge_batch(batch[:midpoint])
            judge_batch(batch[midpoint:])
            return
        for result in judged:
            judgments[int(result['image_id'])] = result

    candidates = list(unique_results.values())
    for start in range(0, len(candidates), batch_size):
        judge_batch(candidates[start : start + batch_size])

    for results in results_by_family.values():
        for result in results:
            judgment = judgments.get(int(result['image_id']))
            if judgment is None:
                continue
            result['semantic_grade'] = judgment.get('semantic_grade')
            result['semantic_label'] = judgment.get('semantic_label')
            result['semantic_reason'] = judgment.get('semantic_reason')
    return errors

async def _judge_runs_async(
    runs: list[dict[str, object]],
    semantic_judge: object,
    *,
    max_concurrency: int,
) -> list[str]:
    judge_async = getattr(semantic_judge, 'judge_async', None)
    if not callable(judge_async):
        raise TypeError('semantic judge does not provide judge_async')

    candidates: dict[tuple[str, int], dict[str, object]] = {}
    references: dict[tuple[str, int], list[dict[str, object]]] = {}
    query_texts: dict[str, str] = {}
    for run in runs:
        query = run['query']
        query_id = str(query['id'])
        query_texts[query_id] = str(query['query'])
        for result in run['results']:
            key = (query_id, int(result['image_id']))
            candidates.setdefault(key, result)
            references.setdefault(key, []).append(result)

    semaphore = asyncio.Semaphore(max_concurrency)

    async def judge_one(
        key: tuple[str, int],
        result: dict[str, object],
    ) -> tuple[tuple[str, int], dict[str, object] | None, str | None]:
        async with semaphore:
            try:
                judged = await judge_async(
                    query_texts[key[0]],
                    [{**result, 'rank': 1}],
                )
            except Exception as error:  # pragma: no cover - external API
                return key, None, str(error)
        if len(judged) != 1:
            return key, None, 'async judge returned the wrong number of results'
        return key, judged[0], None

    tasks = [judge_one(key, result) for key, result in candidates.items()]
    errors: list[str] = []
    total = len(tasks)
    print(
        f'Judging {total} unique query-image pairs '
        f'with concurrency={max_concurrency}',
        flush=True,
    )
    completed = 0
    for task in asyncio.as_completed(tasks):
        key, judgment, error = await task
        completed += 1
        if error is not None:
            errors.append(f'{key[0]}/{key[1]}: {error}')
        elif judgment is not None:
            for result in references[key]:
                result['semantic_grade'] = judgment.get('semantic_grade')
                result['semantic_label'] = judgment.get('semantic_label')
                result['semantic_reason'] = judgment.get('semantic_reason')
        if completed == total or completed % 10 == 0:
            print(f'  judged {completed}/{total}', flush=True)
    return errors


def _summarize_family(    family: str,
    query_runs: list[dict[str, object]],
    *,
    flat_runs_by_query: dict[str, dict[str, object]],
    index_size_bytes: int,
    flat_index_size_bytes: int,
    image_count: int,
    build_time_seconds: float,
    backend: str,
) -> dict[str, object]:
    latencies = [float(run['latency_ms']) for run in query_runs]
    ndcgs = [
        value
        for run in query_runs
        if (value := semantic_ndcg(run['results'])) is not None
    ]
    overlaps = []
    top1_matches = 0
    semantic_successes = 0
    highly_relevant_successes = 0
    judged_results = 0
    relevant_results = 0
    highly_relevant_results = 0

    for run in query_runs:
        results = run['results']
        query_id = str(run['query']['id'])
        flat_results = flat_runs_by_query[query_id]['results']
        result_ids = {int(result['image_id']) for result in results}
        flat_ids = {int(result['image_id']) for result in flat_results}
        denominator = max(1, len(flat_ids))
        overlaps.append(len(result_ids & flat_ids) / denominator)
        if results and flat_results and results[0]['image_id'] == flat_results[0]['image_id']:
            top1_matches += 1

        grades = [
            int(result['semantic_grade'])
            for result in results
            if result.get('semantic_grade') is not None
        ]
        judged_results += len(grades)
        relevant_results += sum(grade >= 1 for grade in grades)
        highly_relevant_results += sum(grade == 2 for grade in grades)
        semantic_successes += int(any(grade >= 1 for grade in grades))
        highly_relevant_successes += int(any(grade == 2 for grade in grades))

    query_count = len(query_runs)
    return {
        'index_family': family,
        'backend': backend,
        'query_count': query_count,
        'judged_result_count': judged_results,
        'index_size_bytes': index_size_bytes,
        'build_time_seconds': build_time_seconds,
        'mean_query_latency_ms': statistics.mean(latencies) if latencies else None,
        'p95_query_latency_ms': (
            sorted(latencies)[max(0, int(len(latencies) * 0.95) - 1)]
            if latencies
            else None
        ),
        'ann_recall_at_k': statistics.mean(overlaps) if overlaps else None,
        'ann_recall_at_1': top1_matches / query_count if query_count else None,
        'semantic_precision_at_k': (
            relevant_results / judged_results if judged_results else None
        ),
        'highly_relevant_precision_at_k': (
            highly_relevant_results / judged_results if judged_results else None
        ),
        'semantic_hit_at_k': semantic_successes / query_count if query_count else None,
        'highly_relevant_hit_at_k': (
            highly_relevant_successes / query_count if query_count else None
        ),
        'mean_semantic_ndcg_at_k': statistics.mean(ndcgs) if ndcgs else None,
        'bytes_per_vector': index_size_bytes / image_count if image_count else None,
        'compression_ratio_vs_flat': (
            flat_index_size_bytes / index_size_bytes if index_size_bytes else None
        ),
        'queries_per_second': (
            1000 / statistics.mean(latencies) if latencies else None
        ),
    }


def _copy_retrieved_images(
    output_directory: Path,
    runs: list[dict[str, object]],
) -> None:
    images_directory = output_directory / 'images'
    images_directory.mkdir(parents=True, exist_ok=True)
    copied: set[str] = set()
    for run in runs:
        for result in run['results']:
            file_name = str(result['file_name'])
            if file_name in copied:
                continue
            source = Path(str(result['path']))
            destination = images_directory / file_name
            if not destination.exists():
                shutil.copy2(source, destination)
            copied.add(file_name)


def _format_metric(value: object, *, percent: bool = False) -> str:
    if value is None:
        return '—'
    number = float(value)
    return f'{number * 100:.1f}%' if percent else f'{number:.3f}'


def _render_report(
    queries: list[HardQuery],
    runs: list[dict[str, object]],
    summary: dict[str, dict[str, object]],
    *,
    top_k: int,
) -> str:
    summary_rows = []
    for family in DEFAULT_INDEX_FAMILIES:
        if family not in summary:
            continue
        metrics = summary[family]
        summary_rows.append(
            f"""
            <tr>
              <th>{escape(family)}</th>
              <td>{_format_metric(metrics['ann_recall_at_k'], percent=True)}</td>
              <td>{_format_metric(metrics['ann_recall_at_1'], percent=True)}</td>
              <td>{_format_metric(metrics['semantic_precision_at_k'], percent=True)}</td>
              <td>{_format_metric(metrics['highly_relevant_precision_at_k'], percent=True)}</td>
              <td>{_format_metric(metrics['semantic_hit_at_k'], percent=True)}</td>
              <td>{_format_metric(metrics['mean_semantic_ndcg_at_k'])}</td>
              <td>{_format_metric(metrics['mean_query_latency_ms'])}</td>
              <td>{_format_metric(metrics['p95_query_latency_ms'])}</td>
              <td>{_format_metric(metrics['build_time_seconds'])}</td>
              <td>{int(metrics['index_size_bytes']) / 1024 / 1024:.2f}</td>
              <td>{_format_metric(metrics['bytes_per_vector'])}</td>
              <td>{_format_metric(metrics['compression_ratio_vs_flat'])}x</td>
            </tr>
            """
        )

    runs_by_query: dict[str, list[dict[str, object]]] = {}
    for run in runs:
        runs_by_query.setdefault(str(run['query']['id']), []).append(run)

    query_sections = []
    for query in queries:
        family_sections = []
        for run in runs_by_query[query.id]:
            result_cards = []
            for result in run['results']:
                grade = result.get('semantic_grade')
                label = 'not judged' if grade is None else f"{grade} · {result.get('semantic_label')}"
                result_cards.append(
                    f"""
                    <article class="result">
                      <img src="images/{escape(str(result['file_name']))}" alt="">
                      <div>
                        <strong>#{result['rank']} · {float(result['score']):.4f}</strong>
                        <span>{escape(label)}</span>
                        <p>{escape(str(result.get('semantic_reason') or ''))}</p>
                      </div>
                    </article>
                    """
                )
            family_sections.append(
                f"""
                <section class="family">
                  <h3>{escape(str(run['index_family']))}
                    <small>{float(run['latency_ms']):.3f} ms</small>
                  </h3>
                  <div class="results">{''.join(result_cards)}</div>
                </section>
                """
            )
        query_sections.append(
            f"""
            <section class="query">
              <p>{escape(query.category)} · {escape(query.difficulty)}</p>
              <h2>{escape(query.query)}</h2>
              {''.join(family_sections)}
            </section>
            """
        )

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>FAISS index comparison</title>
  <style>
    :root {{ --paper:#f5f2eb; --card:#fff; --ink:#17201f; --muted:#65716d; --line:#ddd8cf; --accent:#c84f31; }}
    * {{ box-sizing:border-box; }}
    body {{ margin:0; background:var(--paper); color:var(--ink); font-family:system-ui,sans-serif; }}
    main {{ width:min(1500px,calc(100% - 32px)); margin:auto; padding:36px 0 72px; }}
    h1,h2,h3,p {{ margin-top:0; }}
    .intro {{ max-width:850px; }}
    .intro p,.query>p {{ color:var(--muted); }}
    .table-wrap {{ overflow:auto; background:var(--card); border:1px solid var(--line); border-radius:18px; margin:24px 0; }}
    table {{ width:100%; border-collapse:collapse; min-width:1000px; }}
    th,td {{ padding:14px; text-align:right; border-bottom:1px solid var(--line); }}
    th:first-child {{ text-align:left; }}
    thead th {{ color:var(--muted); font-size:.76rem; text-transform:uppercase; letter-spacing:.06em; }}
    .query {{ background:var(--card); border:1px solid var(--line); border-radius:20px; padding:20px; margin:20px 0; }}
    .query>p {{ margin-bottom:6px; font-size:.78rem; text-transform:uppercase; letter-spacing:.08em; }}
    .family {{ margin-top:22px; }}
    .family h3 {{ display:flex; justify-content:space-between; border-bottom:1px solid var(--line); padding-bottom:8px; }}
    .family small {{ color:var(--muted); font-weight:400; }}
    .results {{ display:grid; grid-template-columns:repeat(5,minmax(150px,1fr)); gap:10px; }}
    .result {{ border:1px solid var(--line); border-radius:12px; overflow:hidden; }}
    .result img {{ display:block; width:100%; aspect-ratio:4/3; object-fit:cover; background:#ddd; }}
    .result div {{ padding:10px; }}
    .result span {{ display:block; color:var(--accent); font-size:.8rem; margin-top:4px; }}
    .result p {{ color:var(--muted); font-size:.82rem; line-height:1.4; margin:8px 0 0; }}
    @media(max-width:900px) {{ .results {{ grid-template-columns:repeat(2,1fr); }} }}
  </style>
</head>
<body>
<main>
  <section class="intro">
    <p>Phase 2 · vector-quantized retrieval</p>
    <h1>FAISS index comparison</h1>
    <p>The same CLIP embeddings and caption queries are used for every index. Retrieved images are judged by the same multimodal judge.</p>
  </section>
  <div class="table-wrap">
    <table>
      <thead><tr><th>Index type</th><th>ANN Recall@{top_k} vs exact Flat</th><th>ANN Recall@1</th><th>Relevant retrieved images (Precision@{top_k})</th><th>Highly relevant retrieved images@{top_k}</th><th>Queries with a relevant result (Hit@{top_k})</th><th>Semantic ranking quality (nDCG@{top_k})</th><th>Mean query latency (ms)</th><th>P95 query latency (ms)</th><th>Index build time (s)</th><th>Index storage (MiB)</th><th>Bytes per vector</th><th>Compression vs Flat</th></tr></thead>
      <tbody>{''.join(summary_rows)}</tbody>
    </table>
  </div>
  {''.join(query_sections)}
</main>
</body>
</html>
"""


def refresh_index_benchmark_report(
    output_directory: str | Path = Path('outputs/phase2/index-comparison'),
) -> IndexBenchmarkRun:
    """Recompute summary metrics and HTML from saved benchmark results."""
    output_directory = Path(output_directory)
    results_path = output_directory / 'results.json'
    payload = json.loads(results_path.read_text(encoding='utf-8'))
    runs: list[dict[str, object]] = payload['runs']
    previous_summary = payload['summary']
    configuration = payload['configuration']
    image_count = int(configuration['image_count'])
    top_k = int(configuration['top_k'])
    flat_index_size_bytes = int(previous_summary['flat']['index_size_bytes'])

    queries_by_id: dict[str, HardQuery] = {}
    for run in runs:
        query_payload = run['query']
        query_id = str(query_payload['id'])
        queries_by_id.setdefault(query_id, HardQuery(**query_payload))

    flat_runs_by_query = {
        str(run['query']['id']): run
        for run in runs
        if run['index_family'] == 'flat'
    }
    summary: dict[str, dict[str, object]] = {}
    for family in DEFAULT_INDEX_FAMILIES:
        family_runs = [run for run in runs if run['index_family'] == family]
        previous = previous_summary[family]
        summary[family] = _summarize_family(
            family,
            family_runs,
            flat_runs_by_query=flat_runs_by_query,
            index_size_bytes=int(previous['index_size_bytes']),
            flat_index_size_bytes=flat_index_size_bytes,
            image_count=image_count,
            build_time_seconds=float(previous['build_time_seconds']),
            backend=str(previous['backend']),
        )

    payload['summary'] = summary
    summary_path = output_directory / 'summary.json'
    report_path = output_directory / 'report.html'
    results_path.write_text(json.dumps(payload, indent=2), encoding='utf-8')
    summary_path.write_text(json.dumps(summary, indent=2), encoding='utf-8')
    report_path.write_text(
        _render_report(list(queries_by_id.values()), runs, summary, top_k=top_k),
        encoding='utf-8',
    )
    return IndexBenchmarkRun(
        output_directory=output_directory,
        results_path=results_path,
        summary_path=summary_path,
        report_path=report_path,
        summary=summary,
    )


def repair_index_benchmark_judgments(
    *,
    output_directory: str | Path = Path('outputs/phase2/index-comparison'),
    semantic_judge: SemanticJudge,
    judge_batch_size: int = 10,
) -> IndexBenchmarkRun:
    if judge_batch_size <= 0:
        raise ValueError('judge_batch_size must be positive')

    output_directory = Path(output_directory)
    results_path = output_directory / 'results.json'
    payload = json.loads(results_path.read_text(encoding='utf-8'))
    runs: list[dict[str, object]] = payload['runs']
    queries_by_id: dict[str, HardQuery] = {}

    for run in runs:
        query_payload = run['query']
        query_id = str(query_payload['id'])
        queries_by_id.setdefault(query_id, HardQuery(**query_payload))

    for query_number, query in enumerate(queries_by_id.values(), start=1):
        query_runs = [
            run for run in runs
            if str(run['query']['id']) == query.id
        ]
        results_by_family = {
            str(run['index_family']): run['results']
            for run in query_runs
        }
        missing_count = len({
            int(result['image_id'])
            for results in results_by_family.values()
            for result in results
            if result.get('semantic_grade') is None
        })
        if missing_count == 0:
            continue
        print(
            f'Repairing query {query_number}/{len(queries_by_id)}: '
            f'{missing_count} missing judgments',
            flush=True,
        )
        errors = _judge_unique_results(
            query.query,
            results_by_family,
            semantic_judge,
            batch_size=judge_batch_size,
        )
        for run in query_runs:
            run['judge_errors'] = errors

    old_summary = payload['summary']
    image_count = int(payload['configuration']['image_count'])
    top_k = int(payload['configuration']['top_k'])
    flat_index_size_bytes = int(old_summary['flat']['index_size_bytes'])
    flat_runs_by_query = {
        str(run['query']['id']): run
        for run in runs
        if run['index_family'] == 'flat'
    }
    summary: dict[str, dict[str, object]] = {}
    for family in DEFAULT_INDEX_FAMILIES:
        family_runs = [run for run in runs if run['index_family'] == family]
        previous = old_summary[family]
        summary[family] = _summarize_family(
            family,
            family_runs,
            flat_runs_by_query=flat_runs_by_query,
            index_size_bytes=int(previous['index_size_bytes']),
            flat_index_size_bytes=flat_index_size_bytes,
            image_count=image_count,
            build_time_seconds=float(previous['build_time_seconds']),
            backend=str(previous['backend']),
        )

    queries = list(queries_by_id.values())
    payload['summary'] = summary
    payload['runs'] = runs
    summary_path = output_directory / 'summary.json'
    report_path = output_directory / 'report.html'
    results_path.write_text(json.dumps(payload, indent=2), encoding='utf-8')
    summary_path.write_text(json.dumps(summary, indent=2), encoding='utf-8')
    report_path.write_text(
        _render_report(queries, runs, summary, top_k=top_k),
        encoding='utf-8',
    )

    return IndexBenchmarkRun(
        output_directory=output_directory,
        results_path=results_path,
        summary_path=summary_path,
        report_path=report_path,
        summary=summary,
    )


def run_index_benchmark(
    engine: ImageSearch,
    *,
    queries_path: str | Path = Path('data/benchmarks/queries.json'),
    output_directory: str | Path = Path('outputs/phase2/index-comparison'),
    top_k: int = 5,
    limit: int = 15,
    semantic_judge: SemanticJudge | None = None,
    judge_batch_size: int = 10,
    judge_concurrency: int = 5,
    index_config_path: str | Path | None = DEFAULT_FROZEN_INDEX_CONFIG,
    backend: str = 'auto',
    nlist: int = 128,
    nprobe: int = 32,
    m: int = 32,
    nbits: int = 6,
) -> IndexBenchmarkRun:
    if top_k <= 0 or limit <= 0 or judge_batch_size <= 0 or judge_concurrency <= 0:
        raise ValueError(
            'top_k, limit, judge_batch_size, and judge_concurrency must be positive'
        )

    frozen_config: dict[str, object] | None = None
    families = DEFAULT_INDEX_FAMILIES
    if index_config_path is not None:
        frozen_config = load_frozen_index_config(index_config_path)
        dataset = frozen_config['dataset']
        embedding = frozen_config['embedding']
        ivf = frozen_config['ivf']
        pq = frozen_config['pq']
        opq = frozen_config['opq']
        expected_count = int(dataset['indexed_vectors'])
        if len(engine.images) != expected_count:
            raise ValueError(
                f'frozen config requires {expected_count} indexed vectors; '
                f'engine contains {len(engine.images)}'
            )
        if engine.model_name != embedding['model']:
            raise ValueError('embedding model does not match frozen index config')
        if int(engine.image_vectors.shape[1]) != int(embedding['dimension']):
            raise ValueError('embedding dimension does not match frozen index config')
        if engine.seed != int(frozen_config['seed']):
            raise ValueError('sampling seed does not match frozen index config')
        if int(dataset['training_vectors']) != expected_count:
            raise ValueError('v1 requires training and indexed vector counts to match')
        families = tuple(frozen_config['index_families'])
        backend = str(frozen_config['backend_preference'])
        nlist = int(ivf['nlist'])
        nprobe = int(ivf['nprobe'])
        m = int(pq['m'])
        nbits = int(pq['nbits'])
        opq_dim = int(opq['output_dimension'])
    else:
        opq_dim = int(engine.image_vectors.shape[1])

    queries = load_hard_queries(queries_path)[:limit]
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    specs = [
        Phase2AIndexSpec(
            index_family=family,
            backend=backend,
            output_root=output_directory / 'indexes',
            sample_size=len(engine.images),
            seed=engine.seed,
            nlist=min(nlist, max(1, len(engine.images))),
            nprobe=min(nprobe, max(1, len(engine.images))),
            m=m,
            nbits=nbits,
            opq_dim=opq_dim,
            training_sample_size=len(engine.images),
        )
        for family in families
    ]

    print(f'Building {len(specs)} indexes over {len(engine.images)} images', flush=True)
    build_results = build_phase2a_index_suite(engine, specs)
    bundles = {
        result.spec.index_family: load_index_bundle(result.bundle_dir)
        for result in build_results
    }
    flat_index_size_bytes = next(
        result.index_size_bytes
        for result in build_results
        if result.spec.index_family == 'flat'
    )

    print(f'Encoding {len(queries)} benchmark queries', flush=True)
    query_vectors = engine.encode_texts([query.query for query in queries])
    runs: list[dict[str, object]] = []

    for query_number, (query, query_vector) in enumerate(
        zip(queries, query_vectors, strict=True),
        start=1,
    ):
        print(f'Retrieving query {query_number}/{len(queries)}: {query.query}', flush=True)
        query_runs: dict[str, dict[str, object]] = {}
        results_by_family: dict[str, list[dict[str, object]]] = {}
        for family in DEFAULT_INDEX_FAMILIES:
            start_time = time.perf_counter()
            results = search_index_bundle(bundles[family], query_vector, top_k=top_k)
            latency_ms = (time.perf_counter() - start_time) * 1000
            for rank, result in enumerate(results, start=1):
                result['rank'] = rank
            results_by_family[family] = results
            query_runs[family] = {
                'query': asdict(query),
                'index_family': family,
                'latency_ms': latency_ms,
                'results': results,
                'judge_errors': [],
            }

        for run in query_runs.values():
            runs.append(run)

    if semantic_judge is not None and callable(
        getattr(semantic_judge, 'judge_async', None)
    ):
        judge_errors = asyncio.run(
            _judge_runs_async(
                runs,
                semantic_judge,
                max_concurrency=judge_concurrency,
            )
        )
        for run in runs:
            run['judge_errors'] = judge_errors
    elif semantic_judge is not None:
        for query in queries:
            query_runs = [
                run for run in runs
                if str(run['query']['id']) == query.id
            ]
            results_by_family = {
                str(run['index_family']): run['results']
                for run in query_runs
            }
            judge_errors = _judge_unique_results(
                query.query,
                results_by_family,
                semantic_judge,
                batch_size=judge_batch_size,
            )
            for run in query_runs:
                run['judge_errors'] = judge_errors

    flat_runs_by_query = {
        str(run['query']['id']): run
        for run in runs
        if run['index_family'] == 'flat'
    }
    summary: dict[str, dict[str, object]] = {}
    for build_result in build_results:
        family = build_result.spec.index_family
        family_runs = [run for run in runs if run['index_family'] == family]
        summary[family] = _summarize_family(
            family,
            family_runs,
            flat_runs_by_query=flat_runs_by_query,
            index_size_bytes=build_result.index_size_bytes,
            flat_index_size_bytes=flat_index_size_bytes,
            image_count=len(engine.images),
            build_time_seconds=build_result.build_time_seconds,
            backend=build_result.backend,
        )

    payload = {
        'configuration': {
            'query_count': len(queries),
            'top_k': top_k,
            'judge_enabled': semantic_judge is not None,
            'judge_batch_size': judge_batch_size,
            'judge_concurrency': judge_concurrency,
            'judge_mode': (
                'async_pairwise'
                if semantic_judge is not None
                and callable(getattr(semantic_judge, 'judge_async', None))
                else 'sync_batched'
            ),
            'families': list(families),
            'frozen_index_config': frozen_config,
            'image_count': len(engine.images),
            'model': engine.model_name,
            'seed': engine.seed,
        },
        'summary': summary,
        'runs': runs,
    }
    results_path = output_directory / 'results.json'
    summary_path = output_directory / 'summary.json'
    report_path = output_directory / 'report.html'
    results_path.write_text(json.dumps(payload, indent=2), encoding='utf-8')
    summary_path.write_text(json.dumps(summary, indent=2), encoding='utf-8')
    _copy_retrieved_images(output_directory, runs)
    report_path.write_text(
        _render_report(queries, runs, summary, top_k=top_k),
        encoding='utf-8',
    )

    return IndexBenchmarkRun(
        output_directory=output_directory,
        results_path=results_path,
        summary_path=summary_path,
        report_path=report_path,
        summary=summary,
    )
