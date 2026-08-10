from __future__ import annotations

import html
import json
import math
import statistics
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

from multimodal_rag_failure_atlas.caption_generation import (
    CAPTION_INDEX_FAMILIES,
    CaptionIndexSuite,
)
from multimodal_rag_failure_atlas.judge import semantic_ndcg, summarize_judgments


DEFAULT_OUTPUT = Path('outputs/phase5/retrieval-generation-link')
DEFAULT_GENERATION_RESULTS = Path('outputs/phase4/caption-generation-q10/results.json')


def _load_queries(path: str | Path, limit: int) -> list[dict[str, str]]:
    payload = json.loads(Path(path).read_text(encoding='utf-8'))
    items = payload.get('queries', payload) if isinstance(payload, dict) else payload
    queries = [
        {
            'id': str(item.get('id', index)),
            'query': str(item.get('query', item.get('text', ''))),
        }
        for index, item in enumerate(items)
        if item.get('query', item.get('text'))
    ]
    return queries[:limit]


def _mean(values: list[float]) -> float | None:
    return statistics.mean(values) if values else None


def _median(values: list[float]) -> float | None:
    return statistics.median(values) if values else None


def _search(
    suite: CaptionIndexSuite,
    family: str,
    query_vector: np.ndarray,
    top_k: int,
) -> tuple[list[dict[str, object]], float]:
    index = suite.indexes[family]
    start = time.perf_counter()
    scores, rows = index.search(query_vector, top_k)
    latency_ms = (time.perf_counter() - start) * 1000
    results: list[dict[str, object]] = []
    for rank, (score, row_index) in enumerate(
        zip(scores[0], rows[0], strict=True), start=1
    ):
        row_index = int(row_index)
        if row_index < 0:
            continue
        results.append(
            {
                **suite.records[row_index],
                '_row_index': row_index,
                'rank': rank,
                'similarity': float(score),
            }
        )
    return results, latency_ms


def _rerank_exact(
    suite: CaptionIndexSuite,
    query_vector: np.ndarray,
    candidates: list[dict[str, object]],
    top_k: int,
) -> list[int]:
    query = query_vector[0]
    scored = [
        (
            float(np.dot(query, suite.embeddings[int(candidate['_row_index'])])),
            int(candidate['_row_index']),
        )
        for candidate in candidates
    ]
    scored.sort(key=lambda item: item[0], reverse=True)
    return [row_index for _, row_index in scored[:top_k]]


def _ensure_embeddings(suite: CaptionIndexSuite) -> None:
    if hasattr(suite, 'embeddings'):
        return
    suite.embeddings = np.vstack(
        [suite.text_encoder(str(record['text'])) for record in suite.records]
    ).astype(np.float32, copy=False)


def _retrieval_metrics(
    *,
    flat_top_k: list[int],
    approximate_top_k: list[int],
    approximate_candidates: list[dict[str, object]],
    reranked_top_k: list[int],
    top_k: int,
) -> dict[str, float]:
    flat_set = set(flat_top_k)
    approximate_set = set(approximate_top_k)
    candidate_set = {int(item['_row_index']) for item in approximate_candidates}
    reranked_set = set(reranked_top_k)
    denominator = max(top_k, 1)
    return {
        'exact_neighbour_recovery_at_k': len(flat_set & approximate_set) / denominator,
        'flat_neighbour_coverage_at_candidate_k': len(flat_set & candidate_set) / denominator,
        'reranked_recovery_at_k': len(flat_set & reranked_set) / denominator,
    }


def _judge_one(
    semantic_judge: object,
    query: str,
    results: list[dict[str, object]],
) -> list[dict[str, object]]:
    return getattr(semantic_judge, 'judge')(query, results)


def _load_generation_results(path: str | Path) -> dict[tuple[str, str], dict[str, object]]:
    records = json.loads(Path(path).read_text(encoding='utf-8'))
    return {
        (str(record['query_id']), str(record['index_family'])): record
        for record in records
    }


def _generation_metrics(record: dict[str, object] | None) -> dict[str, object]:
    if not record:
        return {
            'generation_query_fidelity': None,
            'generation_attribute_relation_fidelity': None,
            'generation_visual_coherence': None,
            'generation_latency_ms': None,
        }
    judgment = record.get('judgment') or {}
    return {
        'generation_query_fidelity': judgment.get('query_fidelity'),
        'generation_attribute_relation_fidelity': judgment.get(
            'attribute_relation_fidelity'
        ),
        'generation_visual_coherence': judgment.get('visual_coherence'),
        'generation_latency_ms': record.get('generation_latency_ms'),
    }


def _summarize(rows: list[dict[str, object]]) -> dict[str, object]:
    summary: dict[str, object] = {}
    numeric_fields = (
        'exact_neighbour_recovery_at_k',
        'flat_neighbour_coverage_at_candidate_k',
        'reranked_recovery_at_k',
        'caption_search_latency_ms',
        'retrieval_vlm_mean_grade',
        'retrieval_vlm_highly_relevant_precision_at_k',
        'retrieval_vlm_ndcg_at_k',
        'generation_query_fidelity',
        'generation_attribute_relation_fidelity',
        'generation_visual_coherence',
        'generation_latency_ms',
    )
    for field in numeric_fields:
        values = [float(row[field]) for row in rows if row.get(field) is not None]
        summary[f'{field}_mean'] = _mean(values)
        summary[f'{field}_median'] = _median(values)
    summary['query_count'] = len({str(row['query_id']) for row in rows})
    summary['row_count'] = len(rows)
    summary['generation_judged_count'] = sum(
        row.get('generation_query_fidelity') is not None for row in rows
    )
    summary['retrieval_vlm_judged_count'] = sum(
        row.get('retrieval_vlm_mean_grade') is not None for row in rows
    )
    return summary


def _spearman(x_values: list[float], y_values: list[float]) -> float | None:
    if len(x_values) < 3 or len(x_values) != len(y_values):
        return None
    try:
        from scipy.stats import spearmanr

        value = spearmanr(x_values, y_values).statistic
        return float(value) if not math.isnan(float(value)) else None
    except (ImportError, ValueError):
        return None


def _write_scatter(rows: list[dict[str, object]], output_path: Path) -> None:
    paired = [
        row
        for row in rows
        if row.get('retrieval_vlm_mean_grade') is not None
        and row.get('generation_query_fidelity') is not None
    ]
    try:
        import matplotlib.pyplot as plt
    except ImportError:  # pragma: no cover - project dependency
        return
    colors = {
        'flat': '#123b3a',
        'ivf-flat': '#2a6f68',
        'pq': '#d9784a',
        'opq': '#bd4f36',
        'ivf-pq': '#8b2f23',
    }
    figure, axis = plt.subplots(figsize=(7.5, 4.8))
    for family in CAPTION_INDEX_FAMILIES:
        family_rows = [row for row in paired if row['index_family'] == family]
        if family_rows:
            axis.scatter(
                [row['retrieval_vlm_mean_grade'] for row in family_rows],
                [row['generation_query_fidelity'] for row in family_rows],
                label=family,
                color=colors[family],
                alpha=0.8,
            )
    axis.set_xlabel('VLM retrieval relevance (mean grade, 0–2)')
    axis.set_ylabel('Generated-image query fidelity (1–5)')
    axis.set_title('Retrieved visual relevance and generation fidelity')
    axis.set_xlim(-0.05, 2.05)
    axis.set_ylim(0.8, 5.2)
    axis.legend(frameon=False, fontsize=8)
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def _render_report(
    summary: dict[str, dict[str, object]],
    rows: list[dict[str, object]],
    output_directory: Path,
    *,
    top_k: int,
    candidate_k: int,
    correlation: float | None,
) -> str:
    def metric(value: object, digits: int = 3) -> str:
        return '—' if value is None else f'{float(value):.{digits}f}'

    table_rows = []
    for family in CAPTION_INDEX_FAMILIES:
        values = summary.get(family, {})
        table_rows.append(
            '<tr>'
            f'<th>{html.escape(family)}</th>'
            f'<td>{metric(values.get("exact_neighbour_recovery_at_k_mean") * 100 if values.get("exact_neighbour_recovery_at_k_mean") is not None else None, 1)}%</td>'
            f'<td>{metric(values.get("flat_neighbour_coverage_at_candidate_k_mean") * 100 if values.get("flat_neighbour_coverage_at_candidate_k_mean") is not None else None, 1)}%</td>'
            f'<td>{metric(values.get("reranked_recovery_at_k_mean") * 100 if values.get("reranked_recovery_at_k_mean") is not None else None, 1)}%</td>'
            f'<td>{metric(values.get("retrieval_vlm_mean_grade_mean"))}</td>'
            f'<td>{metric(values.get("retrieval_vlm_ndcg_at_k_mean"))}</td>'
            f'<td>{metric(values.get("generation_query_fidelity_mean"), 2)}</td>'
            f'<td>{metric(values.get("generation_attribute_relation_fidelity_mean"), 2)}</td>'
            f'<td>{metric(values.get("generation_visual_coherence_mean"), 2)}</td>'
            '</tr>'
        )
    case_rows = []
    for row in rows:
        if row.get('generation_query_fidelity') is None:
            continue
        captions = '<ol>' + ''.join(
            f'<li>{html.escape(str(item.get("text", "")))}</li>'
            for item in row.get('retrieved_captions', [])
        ) + '</ol>'
        case_rows.append(
            '<article class="case">'
            f'<h3>{html.escape(str(row["index_family"]))} · {html.escape(str(row["query"]))}</h3>'
            f'<p>Retrieval VLM grade: {metric(row.get("retrieval_vlm_mean_grade"))} · '
            f'Generation fidelity: {metric(row.get("generation_query_fidelity"), 1)}</p>'
            f'<details><summary>Retrieved captions</summary>{captions}</details>'
            '</article>'
        )
    image_path = 'retrieval_generation_scatter.png'
    return f'''<!doctype html>
<html><head><meta charset="utf-8"><title>Retrieval-to-generation link</title>
<style>
body{{font-family:Arial,sans-serif;max-width:1400px;margin:2rem auto;padding:0 1rem;color:#102b2a;background:#f7f3eb}}
table{{border-collapse:collapse;width:100%;background:white}} th,td{{border:1px solid #ddd;padding:.65rem;text-align:right}} th:first-child,td:first-child{{text-align:left}}
th{{background:#123b3a;color:white}} img{{max-width:760px;background:white;padding:1rem}} .case{{background:white;border:1px solid #ddd;border-radius:10px;padding:1rem;margin:.75rem 0}}
</style></head><body>
<h1>Retrieval-to-generation link</h1>
<p>Ten fixed caption queries, five caption indexes, top-{top_k} results, and the existing Q10 generation judgments.</p>
<h2>Methodology</h2>
<p>This experiment links caption retrieval quality to downstream image-generation quality. It uses the same 5,000 primary image captions, CLIP text embeddings, and five FAISS caption indexes used by the generation benchmark: Flat, IVF-Flat, PQ, OPQ, and IVF-PQ.</p>
<ol>
<li><strong>Query set:</strong> the first ten fixed queries from the benchmark manifest are used. Their identifiers are also used to locate the corresponding saved generation records.</li>
<li><strong>Retrieval:</strong> each query is encoded once and searched in every index. The index returns five displayed results and a 50-item candidate pool. Search latency is measured around the FAISS search for that candidate pool.</li>
<li><strong>Exact reference:</strong> Flat is treated as the reference ranking. Recovery@5 is the fraction of Flat's five results found in an index's top five. Candidate coverage@50 is the fraction found anywhere in the index's top 50.</li>
<li><strong>Exact reranking:</strong> the approximate top-50 candidates are rescored with the original, uncompressed caption embeddings. The reranked top five are compared with Flat to show how much loss came from compressed-distance misordering.</li>
<li><strong>Retrieval VLM judgement:</strong> for every query/index pair, the original query and the five associated retrieved images are sent to the structured multimodal judge. Each image receives grade 0 (irrelevant), 1 (semantically close), or 2 (highly relevant). Mean grade, highly-relevant precision, and nDCG@5 are computed from those five grades.</li>
<li><strong>Generation join:</strong> the existing Q10 generation results are joined by <code>(query_id, index_family)</code>. The saved scores are query fidelity, attribute/relation fidelity, visual coherence, and generation latency. Images are not regenerated in this experiment.</li>
<li><strong>Aggregate comparison:</strong> the report averages and takes the median across ten queries for each index. The reported Spearman value uses the 50 paired retrieval/generation rows and describes association only; it is not a causal estimate.</li>
</ol>
<p><strong>Important limitation:</strong> this is a ten-query consolidation study. It demonstrates a connected measurement path, but it is too small to establish a general law about index choice and image-generation quality.</p>
<h2>Per-index summary</h2>
<table><thead><tr><th>Index</th><th>Exact recovery@{top_k}</th><th>Flat coverage@{candidate_k}</th><th>Recovery after reranking</th><th>VLM retrieval grade</th><th>VLM nDCG@{top_k}</th><th>Generation fidelity</th><th>Attributes/relations</th><th>Coherence</th></tr></thead>
<tbody>{''.join(table_rows)}</tbody></table>
<h2>Retrieval relevance versus generation fidelity</h2>
<p>Descriptive Spearman correlation across paired query/index rows: <strong>{metric(correlation)}</strong>. This is an association, not proof that retrieval caused the generation score.</p>
<img src="{image_path}" alt="Retrieval relevance versus generation fidelity scatter plot">
<h2>How the numbers are measured</h2>
<ul><li><strong>Exact recovery:</strong> percentage of Flat's top-{top_k} caption neighbours also found in an index's top-{top_k}.</li>
<li><strong>Flat coverage:</strong> percentage of Flat's top-{top_k} neighbours present anywhere in the approximate top-{candidate_k}.</li>
<li><strong>Reranked recovery:</strong> recovery after rescoring the approximate candidate pool with full caption embeddings.</li>
<li><strong>VLM retrieval grade:</strong> mean 0–2 relevance grade for the associated retrieved images.</li>
<li><strong>Generation scores:</strong> the saved 1–5 VLM scores for the generated images.</li></ul>
<h2>Query-level evidence</h2><main>{''.join(case_rows)}</main>
</body></html>'''


def run_retrieval_generation_link(
    *,
    comparison: object,
    queries_path: str | Path,
    generation_results_path: str | Path = DEFAULT_GENERATION_RESULTS,
    output_directory: str | Path = DEFAULT_OUTPUT,
    top_k: int = 5,
    candidate_k: int = 50,
    limit: int = 10,
    semantic_judge: object | None = None,
    judge_concurrency: int = 5,
) -> dict[str, object]:
    if top_k <= 0 or candidate_k < top_k:
        raise ValueError('candidate_k must be at least top_k, and both must be positive')
    if limit <= 0:
        raise ValueError('limit must be positive')
    suite = CaptionIndexSuite.from_comparison(comparison)
    _ensure_embeddings(suite)
    queries = _load_queries(queries_path, limit)
    generation = _load_generation_results(generation_results_path)
    rows: list[dict[str, object]] = []
    judge_jobs: dict[tuple[str, str], tuple[str, list[dict[str, object]]]] = {}

    for query_number, item in enumerate(queries, start=1):
        query_vector = suite.text_encoder(item['query']).astype(np.float32, copy=False)
        if query_vector.ndim == 1:
            query_vector = query_vector.reshape(1, -1)
        searched: dict[str, tuple[list[dict[str, object]], float]] = {}
        for family in CAPTION_INDEX_FAMILIES:
            searched[family] = _search(suite, family, query_vector, candidate_k)
        flat_candidates = searched['flat'][0]
        flat_top_k = [int(item['_row_index']) for item in flat_candidates[:top_k]]
        for family in CAPTION_INDEX_FAMILIES:
            candidates, latency_ms = searched[family]
            top_results = candidates[:top_k]
            approximate_top_k = [int(result['_row_index']) for result in top_results]
            reranked_top_k = _rerank_exact(suite, query_vector, candidates, top_k)
            metrics = _retrieval_metrics(
                flat_top_k=flat_top_k,
                approximate_top_k=approximate_top_k,
                approximate_candidates=candidates,
                reranked_top_k=reranked_top_k,
                top_k=top_k,
            )
            generation_record = generation.get((item['id'], family))
            row = {
                'query_id': item['id'],
                'query': item['query'],
                'index_family': family,
                'retrieved_captions': [
                    {key: value for key, value in result.items() if not key.startswith('_')}
                    for result in top_results
                ],
                'caption_search_latency_ms': latency_ms,
                **metrics,
                **_generation_metrics(generation_record),
            }
            rows.append(row)
            if semantic_judge is not None:
                judge_jobs[(item['id'], family)] = (item['query'], top_results)
        print(f'prepared query {query_number}/{len(queries)}', flush=True)

    def apply_judgment(key: tuple[str, str], judged: list[dict[str, object]]) -> None:
        matching = next(
            row for row in rows if (str(row['query_id']), str(row['index_family'])) == key
        )
        summary = summarize_judgments(judged)
        matching['retrieved_captions'] = [
            {key: value for key, value in result.items() if not key.startswith('_')}
            for result in judged
        ]
        matching['retrieval_vlm_mean_grade'] = summary['mean_grade']
        matching['retrieval_vlm_highly_relevant_precision_at_k'] = (
            int(summary['highly_relevant']) / len(judged) if judged else None
        )
        matching['retrieval_vlm_ndcg_at_k'] = semantic_ndcg(judged)

    if semantic_judge is not None and judge_jobs:
        with ThreadPoolExecutor(max_workers=max(1, judge_concurrency)) as executor:
            futures = {
                executor.submit(_judge_one, semantic_judge, query, results): key
                for key, (query, results) in judge_jobs.items()
            }
            for future in as_completed(futures):
                key = futures[future]
                apply_judgment(key, future.result())
                print(f'judged {key[0]} · {key[1]}', flush=True)

    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    for row in rows:
        row.pop('_row_index', None)
    summary = {
        family: _summarize([row for row in rows if row['index_family'] == family])
        for family in CAPTION_INDEX_FAMILIES
    }
    paired = [
        row
        for row in rows
        if row.get('retrieval_vlm_mean_grade') is not None
        and row.get('generation_query_fidelity') is not None
    ]
    correlation = _spearman(
        [float(row['retrieval_vlm_mean_grade']) for row in paired],
        [float(row['generation_query_fidelity']) for row in paired],
    )
    (output_directory / 'retrieval_generation_scatter.png').unlink(missing_ok=True)
    _write_scatter(rows, output_directory / 'retrieval_generation_scatter.png')
    (output_directory / 'results.json').write_text(
        json.dumps(rows, indent=2), encoding='utf-8'
    )
    (output_directory / 'summary.json').write_text(
        json.dumps(
            {
                'configuration': {
                    'queries': str(queries_path),
                    'generation_results': str(generation_results_path),
                    'top_k': top_k,
                    'candidate_k': candidate_k,
                    'limit': limit,
                    'retrieval_vlm_enabled': semantic_judge is not None,
                },
                'summary': summary,
                'retrieval_generation_spearman': correlation,
            },
            indent=2,
        ),
        encoding='utf-8',
    )
    (output_directory / 'report.html').write_text(
        _render_report(
            summary,
            rows,
            output_directory,
            top_k=top_k,
            candidate_k=candidate_k,
            correlation=correlation,
        ),
        encoding='utf-8',
    )
    return {
        'query_count': len(queries),
        'row_count': len(rows),
        'summary': summary,
        'retrieval_generation_spearman': correlation,
        'results_path': str(output_directory / 'results.json'),
        'report_path': str(output_directory / 'report.html'),
    }
