from __future__ import annotations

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


def _summarize_family(
    family: str,
    query_runs: list[dict[str, object]],
    *,
    flat_runs_by_query: dict[str, dict[str, object]],
    index_size_bytes: int,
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
        'mean_overlap_with_flat_at_k': statistics.mean(overlaps) if overlaps else None,
        'top1_agreement_with_flat': top1_matches / query_count if query_count else None,
        'semantic_recall_at_k': semantic_successes / query_count if query_count else None,
        'highly_relevant_recall_at_k': (
            highly_relevant_successes / query_count if query_count else None
        ),
        'mean_semantic_ndcg_at_k': statistics.mean(ndcgs) if ndcgs else None,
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
              <td>{_format_metric(metrics['mean_overlap_with_flat_at_k'], percent=True)}</td>
              <td>{_format_metric(metrics['top1_agreement_with_flat'], percent=True)}</td>
              <td>{_format_metric(metrics['semantic_recall_at_k'], percent=True)}</td>
              <td>{_format_metric(metrics['highly_relevant_recall_at_k'], percent=True)}</td>
              <td>{_format_metric(metrics['mean_semantic_ndcg_at_k'])}</td>
              <td>{_format_metric(metrics['mean_query_latency_ms'])}</td>
              <td>{int(metrics['index_size_bytes']) / 1024 / 1024:.2f}</td>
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
      <thead><tr><th>Index type</th><th>Top-5 results matching exact search</th><th>Same top-ranked image as exact search</th><th>Queries with a relevant image in the top 5</th><th>Queries with a highly relevant image in the top 5</th><th>Ranking quality (mean nDCG@5)</th><th>Average query time (ms)</th><th>Index storage (MiB)</th></tr></thead>
      <tbody>{''.join(summary_rows)}</tbody>
    </table>
  </div>
  {''.join(query_sections)}
</main>
</body>
</html>
"""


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
    report_path.write_text(_render_report(queries, runs, summary), encoding='utf-8')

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
    backend: str = 'auto',
    nlist: int = 128,
    nprobe: int = 32,
    m: int = 32,
    nbits: int = 6,
) -> IndexBenchmarkRun:
    if top_k <= 0 or limit <= 0 or judge_batch_size <= 0:
        raise ValueError('top_k, limit, and judge_batch_size must be positive')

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
        )
        for family in DEFAULT_INDEX_FAMILIES
    ]

    print(f'Building {len(specs)} indexes over {len(engine.images)} images', flush=True)
    build_results = build_phase2a_index_suite(engine, specs)
    bundles = {
        result.spec.index_family: load_index_bundle(result.bundle_dir)
        for result in build_results
    }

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

        if semantic_judge is not None:
            unique_count = len({
                int(result['image_id'])
                for results in results_by_family.values()
                for result in results
            })
            print(f'  judging {unique_count} unique retrieved images', flush=True)
        judge_errors = _judge_unique_results(
            query.query,
            results_by_family,
            semantic_judge,
            batch_size=judge_batch_size,
        )
        for run in query_runs.values():
            run['judge_errors'] = judge_errors
            runs.append(run)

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
            build_time_seconds=build_result.build_time_seconds,
            backend=build_result.backend,
        )

    payload = {
        'configuration': {
            'query_count': len(queries),
            'top_k': top_k,
            'judge_enabled': semantic_judge is not None,
            'judge_batch_size': judge_batch_size,
            'families': list(DEFAULT_INDEX_FAMILIES),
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
    report_path.write_text(_render_report(queries, runs, summary), encoding='utf-8')

    return IndexBenchmarkRun(
        output_directory=output_directory,
        results_path=results_path,
        summary_path=summary_path,
        report_path=report_path,
        summary=summary,
    )
