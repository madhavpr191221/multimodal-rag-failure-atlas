from __future__ import annotations

import asyncio
import json
import statistics
import time
from dataclasses import dataclass
from html import escape
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as functional
from torch import Tensor

from multimodal_rag_failure_atlas.experiment import DEFAULT_MODEL, _feature_tensor, _hugging_face_token
from multimodal_rag_failure_atlas.index_benchmark import DEFAULT_INDEX_FAMILIES
from multimodal_rag_failure_atlas.indexing.faiss_bundles import load_index_bundle, search_index_bundle
from multimodal_rag_failure_atlas.judge import SemanticJudge, semantic_ndcg
from multimodal_rag_failure_atlas.query_manifest import DEFAULT_QUERY_MANIFEST


DEFAULT_BUILD_SUMMARY = Path('outputs/phase2/index-build-v1/build-summary.json')
DEFAULT_OUTPUT_ROOT = Path('outputs/phase3/scaled-retrieval-evaluation')
JUDGE_PROMPT_VERSION = 'caption-image-relevance-v1'


@dataclass(frozen=True, slots=True)
class ScaledEvaluationRun:
    output_directory: Path
    results_path: Path
    summary_path: Path
    report_path: Path
    cache_path: Path
    summary: dict[str, dict[str, object]]


def _load_queries(manifest_path: Path, query_set: str) -> tuple[dict[str, object], list[dict[str, object]]]:
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    details = manifest['query_sets'].get(query_set)
    if details is None:
        raise ValueError(f'unknown query set {query_set!r}')
    count = int(details['count'])
    queries = [query for query in manifest['queries'] if int(query['sample_rank']) <= count]
    if len(queries) != count:
        raise ValueError('query manifest does not satisfy its declared prefix count')
    if len({int(query['source_image_id']) for query in queries}) != count:
        raise ValueError('query set must contain distinct source images')
    return manifest, queries


def _encode_captions(
    texts: list[str],
    *,
    model_name: str = DEFAULT_MODEL,
    device: str = 'auto',
    batch_size: int = 64,
) -> np.ndarray:
    if not texts or any(not text.strip() for text in texts):
        raise ValueError('texts must contain non-empty captions')
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch_device = torch.device(device)
    from transformers import AutoModel, AutoProcessor

    token = _hugging_face_token()
    processor = AutoProcessor.from_pretrained(model_name, token=token)
    model = AutoModel.from_pretrained(model_name, token=token).to(torch_device)
    model.eval()
    batches: list[Tensor] = []
    for start in range(0, len(texts), batch_size):
        inputs = processor(
            text=texts[start : start + batch_size],
            padding=True,
            truncation=True,
            return_tensors='pt',
        )
        inputs = {
            name: value.to(torch_device)
            for name, value in inputs.items()
            if isinstance(value, Tensor)
        }
        with torch.inference_mode():
            output = model.get_text_features(**inputs)
        batches.append(functional.normalize(_feature_tensor(output).float(), dim=-1).cpu())
    return torch.cat(batches).numpy().astype(np.float32, copy=False)


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + '\n',
        encoding='utf-8',
    )
    temporary.replace(path)


def _load_judgment_cache(path: Path) -> dict[str, object]:
    if not path.exists():
        return {'version': 1, 'prompt_version': JUDGE_PROMPT_VERSION, 'judgments': {}}
    payload = json.loads(path.read_text(encoding='utf-8'))
    if payload.get('version') != 1:
        raise ValueError('unsupported judgment cache version')
    return payload


def _cache_key(model: str, query_id: str, image_id: int) -> str:
    return f'{model}|{JUDGE_PROMPT_VERSION}|{query_id}|{image_id}'


async def _judge_with_cache(
    runs: list[dict[str, object]],
    semantic_judge: object,
    *,
    cache_path: Path,
    max_concurrency: int,
) -> list[str]:
    judge_async = getattr(semantic_judge, 'judge_async', None)
    if not callable(judge_async):
        raise TypeError('scaled evaluation requires an asynchronous semantic judge')
    model = str(getattr(semantic_judge, 'model', 'unknown'))
    cache = _load_judgment_cache(cache_path)
    judgments = cache['judgments']
    if not isinstance(judgments, dict):
        raise ValueError('invalid judgment cache')

    references: dict[str, list[dict[str, object]]] = {}
    candidates: dict[str, tuple[str, dict[str, object]]] = {}
    for run in runs:
        query = run['query']
        query_id = str(query['id'])
        for result in run['results']:
            key = _cache_key(model, query_id, int(result['image_id']))
            references.setdefault(key, []).append(result)
            if key not in judgments:
                candidates.setdefault(key, (str(query['query']), result))

    for key, result_references in references.items():
        cached = judgments.get(key)
        if isinstance(cached, dict):
            for result in result_references:
                result.update(cached)

    if not candidates:
        print('All semantic judgments loaded from cache', flush=True)
        return []

    semaphore = asyncio.Semaphore(max_concurrency)

    async def judge_one(key: str, query_text: str, result: dict[str, object]):
        async with semaphore:
            try:
                judged = await judge_async(query_text, [{**result, 'rank': 1}])
            except Exception as error:
                return key, None, str(error)
        if len(judged) != 1:
            return key, None, 'judge returned the wrong number of results'
        return key, judged[0], None

    tasks = [
        judge_one(key, query_text, result)
        for key, (query_text, result) in candidates.items()
    ]
    print(
        f'Judging {len(tasks)} uncached query-image pairs with concurrency={max_concurrency}',
        flush=True,
    )
    errors: list[str] = []
    for completed, task in enumerate(asyncio.as_completed(tasks), start=1):
        key, judgment, error = await task
        if error is not None:
            errors.append(f'{key}: {error}')
        elif judgment is not None:
            cached = {
                'semantic_grade': judgment.get('semantic_grade'),
                'semantic_label': judgment.get('semantic_label'),
                'semantic_reason': judgment.get('semantic_reason'),
            }
            judgments[key] = cached
            for result in references[key]:
                result.update(cached)
        if completed % 10 == 0 or completed == len(tasks):
            cache['model'] = model
            _write_json(cache_path, cache)
            print(f'  judged {completed}/{len(tasks)}', flush=True)
    return errors


def _bootstrap_interval(
    values: list[float],
    *,
    statistic: Callable[[np.ndarray], float],
    resamples: int,
    seed: int,
) -> list[float] | None:
    if not values:
        return None
    array = np.asarray(values, dtype=float)
    if len(array) == 1:
        value = float(statistic(array))
        return [value, value]
    generator = np.random.default_rng(seed)
    estimates = np.empty(resamples, dtype=float)
    for index in range(resamples):
        estimates[index] = statistic(
            generator.choice(array, size=len(array), replace=True)
        )
    lower, upper = np.percentile(estimates, [2.5, 97.5])
    return [float(lower), float(upper)]


def _summarize_family(
    family: str,
    family_runs: list[dict[str, object]],
    flat_runs_by_query: dict[str, dict[str, object]],
    *,
    build_metrics: dict[str, object],
    flat_size_bytes: int,
    top_k: int,
    bootstrap_resamples: int,
    bootstrap_seed: int,
) -> dict[str, object]:
    per_query: dict[str, list[float]] = {
        name: []
        for name in (
            'exact_neighbor_recovery_at_k',
            'exact_top1_agreement',
            'source_image_hit_at_k',
            'source_image_top1_accuracy',
            'semantic_precision_at_k',
            'highly_relevant_precision_at_k',
            'semantic_hit_at_k',
            'mean_semantic_ndcg_at_k',
            'latency_ms',
        )
    }
    judged_results = 0
    expected_results = 0

    for run in family_runs:
        query = run['query']
        results = run['results']
        flat_results = flat_runs_by_query[str(query['id'])]['results']
        result_ids = [int(result['image_id']) for result in results]
        flat_ids = [int(result['image_id']) for result in flat_results]
        source_image_id = int(query['source_image_id'])

        per_query['exact_neighbor_recovery_at_k'].append(
            len(set(result_ids) & set(flat_ids)) / max(1, len(flat_ids))
        )
        per_query['exact_top1_agreement'].append(
            float(bool(result_ids and flat_ids and result_ids[0] == flat_ids[0]))
        )
        per_query['source_image_hit_at_k'].append(float(source_image_id in result_ids[:top_k]))
        per_query['source_image_top1_accuracy'].append(
            float(bool(result_ids and result_ids[0] == source_image_id))
        )
        per_query['latency_ms'].append(float(run['latency_ms']))

        grades = [
            int(result['semantic_grade'])
            for result in results
            if result.get('semantic_grade') is not None
        ]
        expected_results += len(results)
        judged_results += len(grades)
        if grades:
            per_query['semantic_precision_at_k'].append(
                sum(grade >= 1 for grade in grades) / len(grades)
            )
            per_query['highly_relevant_precision_at_k'].append(
                sum(grade == 2 for grade in grades) / len(grades)
            )
            per_query['semantic_hit_at_k'].append(float(any(grade >= 1 for grade in grades)))
            ndcg = semantic_ndcg(results)
            if ndcg is not None:
                per_query['mean_semantic_ndcg_at_k'].append(float(ndcg))

    index_size_bytes = int(build_metrics['index_size_bytes'])
    mean_or_none = lambda values: statistics.mean(values) if values else None
    median_or_none = lambda values: statistics.median(values) if values else None
    min_or_none = lambda values: min(values) if values else None
    max_or_none = lambda values: max(values) if values else None
    summary: dict[str, object] = {
        'index_family': family,
        'backend': build_metrics['backend'],
        'query_count': len(family_runs),
        'judged_result_count': judged_results,
        'expected_result_count': expected_results,
        'judgment_coverage': judged_results / expected_results if expected_results else None,
        'exact_neighbor_recovery_at_k': mean_or_none(per_query['exact_neighbor_recovery_at_k']),
        'exact_top1_agreement': mean_or_none(per_query['exact_top1_agreement']),
        'source_image_hit_at_k': mean_or_none(per_query['source_image_hit_at_k']),
        'source_image_top1_accuracy': mean_or_none(per_query['source_image_top1_accuracy']),
        'semantic_precision_at_k': mean_or_none(per_query['semantic_precision_at_k']),
        'median_semantic_precision_at_k': median_or_none(
            per_query['semantic_precision_at_k']
        ),
        'minimum_semantic_precision_at_k': min_or_none(
            per_query['semantic_precision_at_k']
        ),
        'maximum_semantic_precision_at_k': max_or_none(
            per_query['semantic_precision_at_k']
        ),
        'highly_relevant_precision_at_k': mean_or_none(
            per_query['highly_relevant_precision_at_k']
        ),
        'median_highly_relevant_precision_at_k': median_or_none(
            per_query['highly_relevant_precision_at_k']
        ),
        'semantic_hit_at_k': mean_or_none(per_query['semantic_hit_at_k']),
        'mean_semantic_ndcg_at_k': mean_or_none(per_query['mean_semantic_ndcg_at_k']),
        'median_semantic_ndcg_at_k': median_or_none(
            per_query['mean_semantic_ndcg_at_k']
        ),
        'mean_query_latency_ms': mean_or_none(per_query['latency_ms']),
        'p95_query_latency_ms': float(np.percentile(per_query['latency_ms'], 95)),
        'build_time_seconds': float(build_metrics['concurrent_build_time_seconds']),
        'index_size_bytes': index_size_bytes,
        'bytes_per_vector': float(build_metrics['bytes_per_vector']),
        'compression_ratio_vs_flat': flat_size_bytes / index_size_bytes,
    }

    mean_statistic = lambda values: float(np.mean(values))
    confidence_intervals: dict[str, list[float] | None] = {}
    metrics = (
        'exact_neighbor_recovery_at_k',
        'exact_top1_agreement',
        'source_image_hit_at_k',
        'source_image_top1_accuracy',
        'semantic_precision_at_k',
        'highly_relevant_precision_at_k',
        'semantic_hit_at_k',
        'mean_semantic_ndcg_at_k',
        'latency_ms',
    )
    for offset, metric in enumerate(metrics):
        output_name = 'mean_query_latency_ms' if metric == 'latency_ms' else metric
        confidence_intervals[output_name] = _bootstrap_interval(
            per_query[metric],
            statistic=mean_statistic,
            resamples=bootstrap_resamples,
            seed=bootstrap_seed + offset,
        )
    confidence_intervals['p95_query_latency_ms'] = _bootstrap_interval(
        per_query['latency_ms'],
        statistic=lambda values: float(np.percentile(values, 95)),
        resamples=bootstrap_resamples,
        seed=bootstrap_seed + 100,
    )
    summary['confidence_intervals_95'] = confidence_intervals
    return summary


def _format_value(
    metrics: dict[str, object],
    metric: str,
    *,
    percent: bool = False,
    suffix: str = '',
) -> str:
    value = metrics.get(metric)
    if value is None:
        return '<span class="missing">not judged</span>'
    number = float(value)
    formatted = f'{number * 100:.1f}%' if percent else f'{number:.3f}{suffix}'
    interval = metrics.get('confidence_intervals_95', {}).get(metric)
    if interval is None:
        return formatted
    low, high = interval
    if percent:
        ci = f'{float(low) * 100:.1f}% to {float(high) * 100:.1f}%'
    else:
        ci = f'{float(low):.3f} to {float(high):.3f}{suffix}'
    return f'{formatted}<small>95% CI: {ci}</small>'


def _render_report(
    summary: dict[str, dict[str, object]],
    *,
    query_set: str,
    top_k: int,
    manifest_id: str,
    judge_errors: list[str],
) -> str:
    query_count = int(query_set.removeprefix('q'))
    quality_rows: list[str] = []
    efficiency_rows: list[str] = []
    fidelity_rows: list[str] = []
    for family in DEFAULT_INDEX_FAMILIES:
        metrics = summary[family]
        minimum = metrics.get('minimum_semantic_precision_at_k')
        maximum = metrics.get('maximum_semantic_precision_at_k')
        quality_range = (
            'not judged'
            if minimum is None or maximum is None
            else f'{float(minimum) * 100:.1f}% to {float(maximum) * 100:.1f}%'
        )
        quality_rows.append(
            f'''<tr>
            <th>{escape(family)}</th>
            <td>{_format_value(metrics, 'semantic_precision_at_k', percent=True)}</td>
            <td>{_format_value(metrics, 'median_semantic_precision_at_k', percent=True)}</td>
            <td>{quality_range}</td>
            <td>{_format_value(metrics, 'highly_relevant_precision_at_k', percent=True)}</td>
            <td>{_format_value(metrics, 'semantic_hit_at_k', percent=True)}</td>
            <td>{_format_value(metrics, 'mean_semantic_ndcg_at_k')}</td>
            <td>{_format_value(metrics, 'median_semantic_ndcg_at_k')}</td>
            </tr>'''
        )
        efficiency_rows.append(
            f'''<tr><th>{escape(family)}</th>
            <td>{_format_value(metrics, 'mean_query_latency_ms', suffix=' ms')}</td>
            <td>{_format_value(metrics, 'p95_query_latency_ms', suffix=' ms')}</td>
            <td>{float(metrics['build_time_seconds']):.3f} s</td>
            <td>{int(metrics['index_size_bytes']) / 1024 / 1024:.2f} MiB</td>
            <td>{float(metrics['bytes_per_vector']):.2f}</td>
            <td>{float(metrics['compression_ratio_vs_flat']):.2f}x</td>
            </tr>'''
        )
        fidelity_rows.append(
            f'''<tr><th>{escape(family)}</th>
            <td>{_format_value(metrics, 'exact_neighbor_recovery_at_k', percent=True)}</td>
            <td>{_format_value(metrics, 'exact_top1_agreement', percent=True)}</td>
            <td>{_format_value(metrics, 'source_image_hit_at_k', percent=True)}</td>
            <td>{_format_value(metrics, 'source_image_top1_accuracy', percent=True)}</td>
            </tr>'''
        )
    warning = (
        f'<p class="warning">{len(judge_errors)} judgment requests failed.</p>'
        if judge_errors
        else ''
    )
    return f'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Index retrieval quality comparison</title>
<style>
:root{{--paper:#f6f3ec;--card:#fff;--ink:#12201f;--muted:#66736f;--line:#ddd7cb;--accent:#a74129}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--paper);color:var(--ink);font-family:Inter,system-ui,sans-serif}}
main{{width:min(1800px,calc(100% - 28px));margin:auto;padding:36px 0 64px}}
.eyebrow{{color:var(--accent);text-transform:uppercase;letter-spacing:.12em;font-size:.78rem}}
h1{{margin:.35rem 0 .6rem;font-size:clamp(2rem,4vw,3.6rem)}}.intro{{max-width:980px;color:var(--muted);line-height:1.6}}
.table-wrap{{margin-top:28px;overflow:auto;border:1px solid var(--line);border-radius:18px;background:var(--card)}}
table{{width:100%;min-width:900px;border-collapse:collapse}}th,td{{padding:16px 14px;border-bottom:1px solid var(--line);text-align:right;vertical-align:top}}
th:first-child{{text-align:left;position:sticky;left:0;background:var(--card)}}thead th{{color:var(--muted);font-size:.75rem;text-transform:uppercase;letter-spacing:.06em}}
td small{{display:block;margin-top:5px;color:var(--muted);font-size:.7rem;white-space:nowrap}}.missing{{color:var(--muted)}}.warning{{color:var(--accent)}}
code{{background:#ebe6db;padding:.15rem .35rem;border-radius:5px}}
.metric-guide{{margin-top:28px;padding:26px;background:var(--card);border:1px solid var(--line);border-radius:18px}}
.metric-guide h2{{margin:0 0 8px}}.guide-intro,.ci-note{{color:var(--muted);line-height:1.6}}
.metric-guide dl{{display:grid;grid-template-columns:minmax(260px,340px) 1fr;gap:0;margin:22px 0}}
.metric-guide dt,.metric-guide dd{{margin:0;padding:14px 0;border-top:1px solid var(--line);line-height:1.55}}
.metric-guide dt{{font-weight:750;padding-right:24px}}.metric-guide dd{{color:var(--muted)}}
@media(max-width:760px){{.metric-guide dl{{grid-template-columns:1fr}}.metric-guide dt{{padding-bottom:4px}}.metric-guide dd{{padding-top:0;border-top:0}}}}
</style></head>
<body><main>
<p class="eyebrow">Phase 3 / index quality comparison</p>
<h1>Retrieval quality, speed, and storage on {escape(query_set.upper())}</h1>
<p class="intro">Every index receives the same {query_count} captions and returns five images per caption. The same multimodal judge scores every caption-image pair. Repeated pairs are judged once and reused. Search timing excludes caption encoding and VLM waiting time.</p>
{warning}
<h2>Semantic retrieval quality</h2>
<div class="table-wrap"><table><thead><tr>
<th>Index</th><th>Mean relevant images (Precision@{top_k})</th><th>Median relevant images</th><th>Minimum to maximum</th><th>Mean highly relevant images</th><th>Captions with at least one relevant image (Hit@{top_k})</th><th>Mean ranking quality (nDCG@{top_k})</th><th>Median ranking quality</th>
</tr></thead><tbody>{''.join(quality_rows)}</tbody></table></div>
<h2>Speed and storage</h2>
<div class="table-wrap"><table><thead><tr><th>Index</th><th>Mean search time</th><th>P95 search time</th><th>Build time</th><th>Storage</th><th>Bytes per vector</th><th>Compression vs Flat</th></tr></thead><tbody>{''.join(efficiency_rows)}</tbody></table></div>
<h2>Index fidelity checks</h2>
<p class="intro">These checks compare indexes with Flat or with the caption's original COCO image. They support the semantic-quality result but are not the main quality score.</p>
<div class="table-wrap"><table><thead><tr><th>Index</th><th>Exact-neighbour recovery@{top_k}</th><th>Exact top-1 agreement</th><th>Source-image Hit@{top_k}</th><th>Source-image Top-1 Accuracy</th></tr></thead><tbody>{''.join(fidelity_rows)}</tbody></table></div>
<section class="metric-guide">
<h2>How each number is measured</h2>
<p class="guide-intro">The VLM first scores each retrieved image as highly relevant, semantically close, or irrelevant. We calculate one score for each caption and index, then summarize those {query_count} caption scores.</p>
<dl>
<dt>Mean relevant images (Precision@{top_k})</dt>
<dd>For each caption, count highly relevant plus semantically close images and divide by {top_k}. The mean is the average of those {query_count} caption scores.</dd>
<dt>Median relevant images</dt>
<dd>Sort the {query_count} caption scores and take the middle value. Half the captions score at or above it and half score at or below it.</dd>
<dt>Minimum to maximum</dt>
<dd>The lowest and highest per-caption Precision@{top_k} scores observed for that index.</dd>
<dt>Mean highly relevant images</dt>
<dd>For each caption, count only images judged highly relevant, divide by {top_k}, and average across captions.</dd>
<dt>Mean and median nDCG@{top_k}</dt>
<dd>nDCG checks whether the strongest matches appear first. A value of 1 means the five judged images are in the best possible order; 0 means none is relevant.</dd>
<dt>Exact-neighbour recovery@{top_k}</dt>
<dd>Flat search supplies the reference top {top_k}. We count how many of those same images appear in another index's top {top_k}, divide by {top_k}, and average across queries. Higher means the compressed index preserves more of Flat's choices.</dd>
<dt>Exact top-1 agreement</dt>
<dd>The percentage of queries for which an index returns the same first image as Flat search.</dd>
<dt>Source-image Hit@{top_k}</dt>
<dd>Each COCO caption has one original paired image. This is the percentage of queries where that image appears anywhere in the retrieved top {top_k}.</dd>
<dt>Source-image Top-1 Accuracy</dt>
<dd>The percentage of queries where the caption's original paired image is the very first retrieved image.</dd>
<dt>Relevant images (Precision@{top_k})</dt>
<dd>The multimodal judge labels each retrieved image as highly relevant, semantically close, or irrelevant. We count highly relevant plus semantically close images, divide by {top_k}, and average across queries.</dd>
<dt>Highly relevant images (Precision@{top_k})</dt>
<dd>We count only images judged highly relevant, divide by {top_k}, and average across queries.</dd>
<dt>Queries with relevant result (Hit@{top_k})</dt>
<dd>The percentage of queries whose top {top_k} contains at least one image judged highly relevant or semantically close.</dd>
<dt>Semantic ranking quality (nDCG@{top_k})</dt>
<dd>This checks whether the best judged images appear near the top. It compares the returned order with the best possible order of those same {top_k} images. A score of 1 is the best possible ordering; 0 means there was no relevant image.</dd>
<dt>Mean query latency</dt>
<dd>The average time, in milliseconds, for one saved index to return top-{top_k} results after a warm-up search. Caption encoding and multimodal judging are not included.</dd>
<dt>P95 query latency</dt>
<dd>The time below which 95% of searches finished. Only the slowest 5% took longer.</dd>
<dt>Index build time</dt>
<dd>The recorded time to train the index when needed, add all 5,000 image vectors, and save the index. The five indexes were built in parallel, so these times include competition for the same CPU.</dd>
<dt>Index storage</dt>
<dd>The size of the saved FAISS index file on disk, shown in MiB.</dd>
<dt>Bytes per vector</dt>
<dd>The saved index size divided by 5,000 indexed image vectors. Lower means less storage per image.</dd>
<dt>Compression vs Flat</dt>
<dd>Flat's index size divided by this index's size. For example, 10x means the index is about ten times smaller than Flat. A value below 1x means it is larger than Flat.</dd>
</dl>
<p class="ci-note"><strong>95% CI:</strong> the small range below each mean comes from repeatedly resampling the {query_count} captions. It shows how much the reported mean may change with a different similar caption sample.</p>
</section>
</main></body></html>'''


def run_scaled_evaluation(
    *,
    query_manifest_path: str | Path = DEFAULT_QUERY_MANIFEST,
    query_set: str = 'q50',
    build_summary_path: str | Path = DEFAULT_BUILD_SUMMARY,
    output_root: str | Path = DEFAULT_OUTPUT_ROOT,
    top_k: int = 5,
    bootstrap_resamples: int = 1000,
    bootstrap_seed: int = 17,
    judge_concurrency: int = 10,
    semantic_judge: SemanticJudge | None = None,
    model_name: str = DEFAULT_MODEL,
    device: str = 'auto',
    text_encoder: Callable[[list[str]], np.ndarray] | None = None,
) -> ScaledEvaluationRun:
    if top_k <= 0 or bootstrap_resamples <= 0 or judge_concurrency <= 0:
        raise ValueError('top_k, bootstrap_resamples, and judge_concurrency must be positive')

    query_manifest_path = Path(query_manifest_path)
    build_summary_path = Path(build_summary_path)
    output_root = Path(output_root)
    output_directory = output_root / query_set
    output_directory.mkdir(parents=True, exist_ok=True)
    results_path = output_directory / 'results.json'
    summary_path = output_directory / 'summary.json'
    report_path = output_directory / 'report.html'
    cache_path = output_root / 'judgment-cache.json'

    manifest, queries = _load_queries(query_manifest_path, query_set)
    build_summary = json.loads(build_summary_path.read_text(encoding='utf-8'))
    build_metrics = {
        str(index['index_family']): index
        for index in build_summary['indexes']
    }
    missing = set(DEFAULT_INDEX_FAMILIES) - set(build_metrics)
    if missing:
        raise ValueError(f'build summary is missing indexes: {sorted(missing)}')

    bundles = {
        family: load_index_bundle(build_metrics[family]['bundle_directory'])
        for family in DEFAULT_INDEX_FAMILIES
    }
    expected_model = str(bundles['flat'].manifest['embedding_model'])
    if model_name != expected_model:
        raise ValueError(f'text model {model_name!r} does not match index model {expected_model!r}')

    texts = [str(query['query']) for query in queries]
    print(f'Encoding {len(texts)} captions with {model_name}', flush=True)
    query_vectors = (
        _encode_captions(texts, model_name=model_name, device=device)
        if text_encoder is None
        else text_encoder(texts)
    )
    if query_vectors.shape[0] != len(queries):
        raise ValueError('text encoder returned the wrong number of vectors')

    for family, bundle in bundles.items():
        search_index_bundle(bundle, query_vectors[0], top_k=top_k)
        print(f'Warmed {family}', flush=True)

    runs: list[dict[str, object]] = []
    for query_number, (query, query_vector) in enumerate(
        zip(queries, query_vectors, strict=True),
        start=1,
    ):
        for family in DEFAULT_INDEX_FAMILIES:
            start_time = time.perf_counter()
            results = search_index_bundle(bundles[family], query_vector, top_k=top_k)
            latency_ms = (time.perf_counter() - start_time) * 1000
            for rank, result in enumerate(results, start=1):
                result['rank'] = rank
            runs.append(
                {
                    'query': query,
                    'index_family': family,
                    'latency_ms': latency_ms,
                    'results': results,
                }
            )
        if query_number % 10 == 0 or query_number == len(queries):
            print(f'  retrieved {query_number}/{len(queries)} captions', flush=True)

    raw_payload = {
        'configuration': {
            'query_manifest': str(query_manifest_path),
            'manifest_id': manifest['manifest_id'],
            'query_set': query_set,
            'query_count': len(queries),
            'top_k': top_k,
            'build_summary': str(build_summary_path),
            'model': model_name,
            'bootstrap_resamples': bootstrap_resamples,
            'bootstrap_seed': bootstrap_seed,
        },
        'judge_errors': [],
        'runs': runs,
    }
    _write_json(results_path, raw_payload)

    judge_errors: list[str] = []
    if semantic_judge is not None:
        judge_errors = asyncio.run(
            _judge_with_cache(
                runs,
                semantic_judge,
                cache_path=cache_path,
                max_concurrency=judge_concurrency,
            )
        )

    flat_runs_by_query = {
        str(run['query']['id']): run
        for run in runs
        if run['index_family'] == 'flat'
    }
    flat_size_bytes = int(build_metrics['flat']['index_size_bytes'])
    summary: dict[str, dict[str, object]] = {}
    for family_number, family in enumerate(DEFAULT_INDEX_FAMILIES):
        summary[family] = _summarize_family(
            family,
            [run for run in runs if run['index_family'] == family],
            flat_runs_by_query,
            build_metrics=build_metrics[family],
            flat_size_bytes=flat_size_bytes,
            top_k=top_k,
            bootstrap_resamples=bootstrap_resamples,
            bootstrap_seed=bootstrap_seed + family_number * 1000,
        )

    final_payload = {**raw_payload, 'judge_errors': judge_errors, 'summary': summary}
    _write_json(results_path, final_payload)
    _write_json(summary_path, summary)
    report_path.write_text(
        _render_report(
            summary,
            query_set=query_set,
            top_k=top_k,
            manifest_id=str(manifest['manifest_id']),
            judge_errors=judge_errors,
        ),
        encoding='utf-8',
    )
    return ScaledEvaluationRun(
        output_directory=output_directory,
        results_path=results_path,
        summary_path=summary_path,
        report_path=report_path,
        cache_path=cache_path,
        summary=summary,
    )
