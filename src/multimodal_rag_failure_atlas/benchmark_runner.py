from __future__ import annotations

import csv
import json
import statistics
import shutil
from collections import Counter
from dataclasses import asdict, dataclass
from html import escape
from pathlib import Path
from typing import Iterable

from multimodal_rag_failure_atlas.benchmarks import HardQuery, load_hard_queries
from multimodal_rag_failure_atlas.experiment import ImageSearch
from multimodal_rag_failure_atlas.judge import SemanticJudge, semantic_ndcg, summarize_judgments


@dataclass(frozen=True, slots=True)
class BenchmarkResult:
    rank: int
    image_id: int
    file_name: str
    similarity: float
    primary_caption: str | None
    captions: list[str]
    semantic_grade: int | None
    semantic_label: str | None
    semantic_reason: str | None

    @classmethod
    def from_mapping(cls, result: dict[str, object], *, rank: int) -> 'BenchmarkResult':
        return cls(
            rank=rank,
            image_id=int(result['image_id']),
            file_name=str(result['file_name']),
            similarity=float(result['score']),
            primary_caption=str(result['primary_caption']) if result.get('primary_caption') else None,
            captions=[str(caption) for caption in result.get('captions', [])],
            semantic_grade=(int(result['semantic_grade']) if result.get('semantic_grade') is not None else None),
            semantic_label=str(result['semantic_label']) if result.get('semantic_label') is not None else None,
            semantic_reason=str(result['semantic_reason']) if result.get('semantic_reason') is not None else None,
        )


@dataclass(frozen=True, slots=True)
class BenchmarkQueryRun:
    query: HardQuery
    results: list[BenchmarkResult]
    judge_error: str | None
    semantic_summary: dict[str, object] | None
    semantic_ndcg_at_k: float | None

    def to_record(self) -> dict[str, object]:
        return {
            'query': asdict(self.query),
            'results': [asdict(result) for result in self.results],
            'judge_error': self.judge_error,
            'semantic_summary': self.semantic_summary,
            'semantic_ndcg_at_k': self.semantic_ndcg_at_k,
        }


@dataclass(frozen=True, slots=True)
class BenchmarkRun:
    queries: list[HardQuery]
    runs: list[BenchmarkQueryRun]
    summary: dict[str, object]
    output_directory: Path
    results_path: Path
    summary_path: Path
    report_path: Path
    json_path: Path


def _serialize_caption_list(captions: Iterable[str]) -> str:
    return json.dumps(list(captions), ensure_ascii=False)


def _search_results(engine: ImageSearch, query: str, top_k: int) -> list[dict[str, object]]:
    return engine.search(query, top_k=top_k)


def _judge_results(
    semantic_judge: SemanticJudge | None,
    query: str,
    results: list[dict[str, object]],
) -> tuple[list[dict[str, object]], str | None]:
    if semantic_judge is None:
        return results, None

    try:
        judged_results = semantic_judge.judge(query, results)
    except Exception as error:  # pragma: no cover - depends on runtime/API
        return results, str(error)

    return judged_results, None


def _build_query_run(
    query: HardQuery,
    *,
    engine: ImageSearch,
    top_k: int,
    semantic_judge: SemanticJudge | None,
) -> BenchmarkQueryRun:
    raw_results = _search_results(engine, query.query, top_k)
    judged_results, judge_error = _judge_results(semantic_judge, query.query, raw_results)
    benchmark_results = [
        BenchmarkResult.from_mapping(result, rank=index)
        for index, result in enumerate(judged_results, start=1)
    ]
    semantic_summary = None
    semantic_ndcg_at_k = None
    if semantic_judge is not None and judge_error is None:
        raw_summary = summarize_judgments(judged_results)
        semantic_ndcg_at_k = semantic_ndcg(judged_results)
        semantic_summary = {
            **raw_summary,
            'ndcg_at_k': semantic_ndcg_at_k,
        }
    return BenchmarkQueryRun(
        query=query,
        results=benchmark_results,
        judge_error=judge_error,
        semantic_summary=semantic_summary,
        semantic_ndcg_at_k=semantic_ndcg_at_k,
    )


def _build_summary(runs: list[BenchmarkQueryRun]) -> dict[str, object]:
    result_count = sum(len(run.results) for run in runs)
    judged_results = [
        result
        for run in runs
        for result in run.results
        if result.semantic_grade is not None
    ]
    top1_results = [run.results[0] for run in runs if run.results]
    category_counts = Counter(run.query.category for run in runs)
    difficulty_counts = Counter(run.query.difficulty for run in runs)
    expected_failure_counts = Counter(run.query.expected_failure for run in runs)
    top1_grade_counts = Counter(
        result.semantic_grade if result.semantic_grade is not None else 'not_judged'
        for result in top1_results
    )
    judge_errors = sum(1 for run in runs if run.judge_error is not None)
    semantic_ndcgs = [run.semantic_ndcg_at_k for run in runs if run.semantic_ndcg_at_k is not None]

    summary = {
        'query_count': len(runs),
        'result_count': result_count,
        'judged_result_count': len(judged_results),
        'judge_error_count': judge_errors,
        'category_counts': dict(sorted(category_counts.items())),
        'difficulty_counts': dict(sorted(difficulty_counts.items())),
        'expected_failure_counts': dict(sorted(expected_failure_counts.items())),
        'top1_grade_counts': dict(sorted(top1_grade_counts.items(), key=lambda item: str(item[0]))),
        'top1_highly_relevant_queries': sum(1 for result in top1_results if result.semantic_grade == 2),
        'top1_semantically_close_queries': sum(1 for result in top1_results if result.semantic_grade == 1),
        'top1_irrelevant_queries': sum(1 for result in top1_results if result.semantic_grade == 0),
        'top1_unjudged_queries': sum(1 for result in top1_results if result.semantic_grade is None),
        'mean_judged_results_per_query': statistics.mean(len(run.results) for run in runs) if runs else 0,
        'mean_semantic_ndcg_at_k': statistics.mean(semantic_ndcgs) if semantic_ndcgs else None,
    }

    if judged_results:
        grade_counts = Counter(int(result.semantic_grade) for result in judged_results if result.semantic_grade is not None)
        total = len(judged_results)
        summary.update(
            {
                'highly_relevant': grade_counts.get(2, 0),
                'semantically_close': grade_counts.get(1, 0),
                'irrelevant': grade_counts.get(0, 0),
                'highly_relevant_rate': grade_counts.get(2, 0) / total,
                'semantically_close_rate': grade_counts.get(1, 0) / total,
                'irrelevant_rate': grade_counts.get(0, 0) / total,
            }
        )
    else:
        summary.update(
            {
                'highly_relevant': 0,
                'semantically_close': 0,
                'irrelevant': 0,
                'highly_relevant_rate': None,
                'semantically_close_rate': None,
                'irrelevant_rate': None,
            }
        )

    return summary


def _write_results_csv(path: Path, runs: list[BenchmarkQueryRun]) -> None:
    rows: list[dict[str, object]] = []
    for run_index, run in enumerate(runs, start=1):
        for result in run.results:
            rows.append(
                {
                    'query_index': run_index,
                    'query_id': run.query.id,
                    'category': run.query.category,
                    'difficulty': run.query.difficulty,
                    'query': run.query.query,
                    'expected_failure': run.query.expected_failure,
                    'source': run.query.source,
                    'notes': run.query.notes,
                    'rank': result.rank,
                    'image_id': result.image_id,
                    'file_name': result.file_name,
                    'similarity': result.similarity,
                    'primary_caption': result.primary_caption,
                    'captions': _serialize_caption_list(result.captions),
                    'semantic_grade': result.semantic_grade,
                    'semantic_label': result.semantic_label,
                    'semantic_reason': result.semantic_reason,
                    'judge_error': run.judge_error,
                }
            )

    fieldnames = [
        'query_index',
        'query_id',
        'category',
        'difficulty',
        'query',
        'expected_failure',
        'source',
        'notes',
        'rank',
        'image_id',
        'file_name',
        'similarity',
        'primary_caption',
        'captions',
        'semantic_grade',
        'semantic_label',
        'semantic_reason',
        'judge_error',
    ]
    with path.open('w', encoding='utf-8', newline='') as file_handle:
        writer = csv.DictWriter(file_handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_summary_json(path: Path, summary: dict[str, object]) -> None:
    path.write_text(json.dumps(summary, indent=2), encoding='utf-8')


def _write_run_json(path: Path, runs: list[BenchmarkQueryRun], queries: list[HardQuery]) -> None:
    payload = {
        'queries': [asdict(query) for query in queries],
        'runs': [run.to_record() for run in runs],
    }
    path.write_text(json.dumps(payload, indent=2), encoding='utf-8')


def _copy_report_images(engine: ImageSearch, output_directory: Path) -> Path:
    image_directory = output_directory / 'images'
    image_directory.mkdir(parents=True, exist_ok=True)
    for image in engine.images:
        source_path = Path(str(image['path']))
        destination_path = image_directory / str(image['file_name'])
        if not destination_path.exists():
            shutil.copy2(source_path, destination_path)
    return image_directory


def _render_result_card(result: BenchmarkResult) -> str:
    captions_html = ''.join(f'<li>{escape(caption)}</li>' for caption in result.captions)
    label = 'Not judged' if result.semantic_grade is None else f'{result.semantic_grade} · {escape(result.semantic_label or "")}'
    reason_html = ''
    if result.semantic_reason:
        reason_html = f'<p class="reason">{escape(result.semantic_reason)}</p>'
    return f'''
      <article class="result-card">
        <div class="result-header">
          <span class="rank">#{result.rank}</span>
          <span class="score">{result.similarity:.4f}</span>
          <span class="grade">{label}</span>
        </div>
        <img src="images/{escape(result.file_name)}" alt="{escape(result.primary_caption or result.file_name)}">
        <div class="result-body">
          <p class="file-name">{escape(result.file_name)}</p>
          <p class="caption">{escape(result.primary_caption or 'No source caption available.')}</p>
          {reason_html}
          <details>
            <summary>Captions ({len(result.captions)})</summary>
            <ol>{captions_html}</ol>
          </details>
        </div>
      </article>
    '''


def _render_html_report(summary: dict[str, object], runs: list[BenchmarkQueryRun]) -> str:
    cards = []
    for run in runs:
        result_cards = ''.join(_render_result_card(result) for result in run.results)
        judge_error_html = f'<p class="error">Judge error: {escape(run.judge_error)}</p>' if run.judge_error else ''
        ndcg_html = f'{run.semantic_ndcg_at_k:.3f}' if run.semantic_ndcg_at_k is not None else '—'
        cards.append(
            f'''
            <section class="query-card">
              <header>
                <div>
                  <p class="meta">{escape(run.query.category)} · {escape(run.query.difficulty)} · expected {escape(run.query.expected_failure)}</p>
                  <h2>{escape(run.query.query)}</h2>
                  <p class="query-source">{escape(run.query.source or 'manual')}</p>
                  <p class="query-notes">{escape(run.query.notes or '')}</p>
                </div>
                <div class="query-stats">
                  <span>nDCG@k {ndcg_html}</span>
                  <span>{len(run.results)} results</span>
                </div>
              </header>
              {judge_error_html}
              <div class="results-grid">
                {result_cards}
              </div>
            </section>
            '''
        )

    summary_cards = ''.join(
        f'<div class="summary-card"><span>{escape(str(key))}</span><strong>{escape(str(value))}</strong></div>'
        for key, value in [
            ('Queries', summary['query_count']),
            ('Results', summary['result_count']),
            ('Judged', summary['judged_result_count']),
            ('High', summary['highly_relevant']),
            ('Close', summary['semantically_close']),
            ('Irrelevant', summary['irrelevant']),
            ('Mean nDCG', '—' if summary['mean_semantic_ndcg_at_k'] is None else f"{summary['mean_semantic_ndcg_at_k']:.3f}"),
        ]
    )

    return f'''
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>MMRA Phase 2B Hard-Query Benchmark Report</title>
  <style>
    :root {{ color-scheme: light; --ink: #16201f; --muted: #64706c; --line: rgba(22,32,31,.1); --paper: #f7f4ee; --card: #fff; --accent: #d85f39; }}
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; font-family: system-ui, sans-serif; color: var(--ink); background: var(--paper); }}
    main {{ width: min(1200px, calc(100% - 24px)); margin: 0 auto; padding: 32px 0 64px; }}
    h1, h2 {{ margin: 0; }}
    .hero {{ margin-bottom: 20px; }}
    .summary-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 12px; margin: 20px 0; }}
    .summary-card {{ background: var(--card); border: 1px solid var(--line); border-radius: 16px; padding: 14px; }}
    .summary-card span {{ display: block; color: var(--muted); font-size: .78rem; text-transform: uppercase; letter-spacing: .08em; }}
    .summary-card strong {{ display: block; margin-top: 8px; font-size: 1.5rem; }}
    .query-card {{ background: var(--card); border: 1px solid var(--line); border-radius: 20px; padding: 18px; margin: 18px 0; }}
    .query-card header {{ display: flex; justify-content: space-between; gap: 12px; align-items: flex-start; margin-bottom: 14px; }}
    .meta {{ margin: 0 0 8px; color: var(--muted); font-size: .8rem; text-transform: uppercase; letter-spacing: .08em; }}
    .query-stats {{ display: flex; flex-direction: column; align-items: flex-end; gap: 4px; color: var(--muted); font-size: .9rem; }}
    .error {{ color: #a23b2a; font-weight: 600; margin: 0 0 12px; }}
    .results-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 14px; }}
    .result-card {{ border: 1px solid var(--line); border-radius: 16px; overflow: hidden; background: #fff; }}
    .result-card img {{ width: 100%; aspect-ratio: 4 / 3; object-fit: cover; display: block; background: #ddd; }}
    .result-header {{ display: flex; gap: 8px; align-items: center; padding: 10px 12px; border-bottom: 1px solid var(--line); font-size: .78rem; font-weight: 700; }}
    .result-header .grade {{ margin-left: auto; color: var(--accent); }}
    .result-body {{ padding: 12px; }}
    .file-name {{ margin: 0 0 8px; color: var(--muted); font-family: ui-monospace, monospace; font-size: .78rem; }}
    .caption {{ margin: 0; font-weight: 700; line-height: 1.45; }}
    .reason {{ margin: 10px 0 0; color: var(--muted); line-height: 1.5; }}
    details {{ margin-top: 12px; }}
    summary {{ cursor: pointer; color: var(--muted); font-size: .9rem; }}
    ol {{ margin: 10px 0 0; padding-left: 20px; color: var(--muted); line-height: 1.5; }}
  </style>
</head>
<body>
  <main>
    <section class="hero">
      <p class="meta">Phase 2B - Hard-query failure benchmark</p>
      <h1>Benchmark report</h1>
      <div class="summary-grid">{summary_cards}</div>
    </section>
    {''.join(cards)}
  </main>
</body>
</html>
'''


def run_hard_query_benchmark(
    engine: ImageSearch,
    *,
    queries_path: str | Path | None = None,
    output_directory: str | Path = Path('outputs/phase2'),
    top_k: int = 5,
    limit: int | None = None,
    semantic_judge: SemanticJudge | None = None,
) -> BenchmarkRun:
    if top_k <= 0:
        raise ValueError('top_k must be positive')
    if limit is not None and limit <= 0:
        raise ValueError('limit must be positive when provided')

    queries = load_hard_queries(queries_path)
    if limit is not None:
        queries = queries[:limit]
    if not queries:
        raise ValueError('benchmark query set is empty')

    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)

    runs = [
        _build_query_run(query, engine=engine, top_k=top_k, semantic_judge=semantic_judge)
        for query in queries
    ]
    summary = _build_summary(runs)

    results_path = output_directory / 'results.csv'
    summary_path = output_directory / 'summary.json'
    json_path = output_directory / 'benchmark.json'
    report_path = output_directory / 'report.html'

    _copy_report_images(engine, output_directory)
    _write_results_csv(results_path, runs)
    _write_summary_json(summary_path, summary)
    _write_run_json(json_path, runs, queries)
    report_path.write_text(_render_html_report(summary, runs), encoding='utf-8')

    return BenchmarkRun(
        queries=queries,
        runs=runs,
        summary=summary,
        output_directory=output_directory,
        results_path=results_path,
        summary_path=summary_path,
        report_path=report_path,
        json_path=json_path,
    )
