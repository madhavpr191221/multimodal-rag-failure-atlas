from __future__ import annotations

import asyncio
import json
import random
import shutil
import statistics
from collections import Counter
from html import escape
from pathlib import Path
import numpy as np
from multimodal_rag_failure_atlas.index_benchmark import DEFAULT_INDEX_FAMILIES
from multimodal_rag_failure_atlas.indexing.faiss_bundles import (
    load_index_bundle,
    search_index_bundle,
)
from multimodal_rag_failure_atlas.judge import (
    FailureAuditResponse,
    _image_data_url,
)
from multimodal_rag_failure_atlas.query_manifest import DEFAULT_QUERY_MANIFEST
from multimodal_rag_failure_atlas.scaled_evaluation import (
    DEFAULT_BUILD_SUMMARY,
    _encode_captions,
    _load_queries,
    _write_json,
)


DEFAULT_OUTPUT = Path('outputs/phase3/index-failure-decomposition')
COMPRESSED_FAMILIES = ('pq', 'opq', 'ivf-pq')
IVF_FAMILIES = ('ivf-flat', 'ivf-pq')
COMPARISON_PROMPT_VERSION = 'flat-vs-approximate-v1'


def classify_lost_neighbor(
    *,
    family: str,
    target_image_id: int,
    normal_top_k_ids: list[int],
    normal_candidate_ids: list[int],
    reranked_top_k_ids: list[int],
    exhaustive_candidate_ids: list[int],
) -> str | None:
    if target_image_id in normal_top_k_ids:
        return None
    if (
        family in IVF_FAMILIES
        and target_image_id not in normal_candidate_ids
        and target_image_id in exhaustive_candidate_ids
    ):
        return 'routing_omission'
    if (
        family in COMPRESSED_FAMILIES
        and target_image_id in normal_candidate_ids
        and target_image_id in reranked_top_k_ids
    ):
        return 'quantized_rank_displacement'
    if (
        family in COMPRESSED_FAMILIES
        and target_image_id not in exhaustive_candidate_ids
    ):
        return 'severe_quantization_displacement'
    return 'unexplained'


def _set_nprobe(index: object, value: int) -> None:
    if hasattr(index, 'nprobe'):
        index.nprobe = value
        return
    quantizer = getattr(index, 'quantizer', None)
    if quantizer is not None and hasattr(quantizer, 'nprobe'):
        quantizer.nprobe = value
        return
    raise TypeError('index does not expose nprobe')


def _result_ids(results: list[dict[str, object]]) -> list[int]:
    return [int(result['image_id']) for result in results]


def _exact_rerank(
    results: list[dict[str, object]],
    query_vector: np.ndarray,
    *,
    original_vectors: np.ndarray,
    row_by_image_id: dict[int, int],
    top_k: int,
) -> list[int]:
    image_ids = _result_ids(results)
    rows = np.asarray([row_by_image_id[image_id] for image_id in image_ids])
    scores = original_vectors[rows] @ query_vector
    order = np.argsort(-scores, kind='stable')[:top_k]
    return [image_ids[int(index)] for index in order]


def _reconstruction_summary(
    bundle: object,
    original_vectors: np.ndarray,
    *,
    recovered_rows: list[int],
    lost_rows: list[int],
) -> dict[str, float | None]:
    index = bundle.index
    if bundle.manifest['index_family'] == 'ivf-pq':
        index.make_direct_map()
    reconstructed = np.vstack(
        [index.reconstruct(row) for row in range(len(original_vectors))]
    ).astype(np.float32, copy=False)
    errors = np.linalg.norm(original_vectors - reconstructed, axis=1)
    return {
        'mean_reconstruction_error': float(np.mean(errors)),
        'p95_reconstruction_error': float(np.percentile(errors, 95)),
        'mean_error_recovered_neighbors': (
            float(np.mean(errors[recovered_rows])) if recovered_rows else None
        ),
        'mean_error_lost_neighbors': (
            float(np.mean(errors[lost_rows])) if lost_rows else None
        ),
    }


def _select_vlm_cases(
    disagreements: dict[str, list[dict[str, object]]],
    *,
    cases_per_family: int,
    seed: int,
) -> list[dict[str, object]]:
    selected: list[dict[str, object]] = []
    for family_number, family in enumerate(COMPRESSED_FAMILIES):
        family_cases = disagreements[family]
        source_failures = [
            case
            for case in family_cases
            if int(case['flat_result']['image_id'])
            == int(case['query']['source_image_id'])
            and int(case['approximate_result']['image_id'])
            != int(case['query']['source_image_id'])
        ]
        priority = source_failures[: min(10, cases_per_family)]
        priority_ids = {str(case['query']['id']) for case in priority}
        remaining = [
            case
            for case in family_cases
            if str(case['query']['id']) not in priority_ids
        ]
        needed = cases_per_family - len(priority)
        if len(remaining) < needed:
            raise ValueError(f'not enough {family} disagreements for VLM audit')
        sampled = random.Random(seed + family_number).sample(remaining, needed)
        for case in priority + sampled:
            selected.append(
                {
                    **case,
                    'case_id': f"{family}-{case['query']['id']}",
                    'comparison': None,
                }
            )
    return selected


def _comparison_cache_key(case: dict[str, object], model: str) -> str:
    return '|'.join(
        (
            model,
            COMPARISON_PROMPT_VERSION,
            str(case['case_id']),
            str(case['flat_result']['image_id']),
            str(case['approximate_result']['image_id']),
        )
    )


async def _compare_cases(
    cases: list[dict[str, object]],
    semantic_judge: object,
    *,
    cache_path: Path,
    concurrency: int,
) -> list[str]:
    async_client = getattr(semantic_judge, 'async_client', None)
    if async_client is None:
        raise TypeError('VLM comparison requires an asynchronous OpenAI client')
    model = str(getattr(semantic_judge, 'model', 'unknown'))
    cache = (
        json.loads(cache_path.read_text(encoding='utf-8'))
        if cache_path.exists()
        else {'version': 1, 'prompt_version': COMPARISON_PROMPT_VERSION, 'comparisons': {}}
    )
    comparisons = cache['comparisons']
    pending: list[tuple[str, dict[str, object]]] = []
    for case in cases:
        key = _comparison_cache_key(case, model)
        if key in comparisons:
            case['comparison'] = comparisons[key]
        else:
            pending.append((key, case))

    if not pending:
        print('All VLM comparisons loaded from cache', flush=True)
        return []

    semaphore = asyncio.Semaphore(concurrency)

    async def compare_one(key: str, case: dict[str, object]):
        query = case['query']
        flat_result = case['flat_result']
        approximate_result = case['approximate_result']
        instructions = (
            'Compare two retrieved images for the caption. Inspect pixels only. '
            'Return the requested structured fields: preferred, approximate_grade, '
            'severity, visual_failure_type, and reason. '
            'preferred must be flat, approximate, or tie. severity must be harmless, '
            'minor, or major. approximate_grade must be 0, 1, or 2. '
            'visual_failure_type must be object, action, attribute, count, '
            'relation, context, fine_detail, or other. Keep reason short.'
        )
        content = [
            {'type': 'input_text', 'text': instructions},
            {'type': 'input_text', 'text': f"Caption: {query['query']}"},
            {'type': 'input_text', 'text': 'Image A: exact Flat result'},
            {
                'type': 'input_image',
                'image_url': _image_data_url(Path(str(flat_result['path']))),
            },
            {'type': 'input_text', 'text': f"Image B: {case['index_family']} result"},
            {
                'type': 'input_image',
                'image_url': _image_data_url(Path(str(approximate_result['path']))),
            },
        ]
        async def request_audit(max_output_tokens: int) -> FailureAuditResponse:
            responses = async_client.responses
            response = await responses.parse(
                model=model,
                input=[{'role': 'user', 'content': content}],
                max_output_tokens=max_output_tokens,
                text_format=FailureAuditResponse,
            )
            parsed = getattr(response, 'output_parsed', None)
            if parsed is None:
                for output in getattr(response, 'output', []):
                    for item in getattr(output, 'content', []):
                        parsed = getattr(item, 'parsed', None)
                        if parsed is not None:
                            break
                    if parsed is not None:
                        break
            if not isinstance(parsed, FailureAuditResponse):
                raise RuntimeError('structured VLM response had no parsed audit')
            return parsed

        async with semaphore:
            try:
                try:
                    parsed = await request_audit(1000)
                except Exception:
                    parsed = await request_audit(2000)
            except Exception as error:
                return key, case, None, str(error)
        return key, case, parsed.model_dump(), None

    tasks = [compare_one(key, case) for key, case in pending]
    print(
        f'Comparing {len(tasks)} Flat-versus-approximate cases '
        f'with concurrency={concurrency}',
        flush=True,
    )
    errors: list[str] = []
    for completed, task in enumerate(asyncio.as_completed(tasks), start=1):
        key, case, comparison, error = await task
        if error is not None:
            errors.append(f"{case['case_id']}: {error}")
        else:
            comparisons[key] = comparison
            case['comparison'] = comparison
        if completed % 5 == 0 or completed == len(tasks):
            cache['model'] = model
            _write_json(cache_path, cache)
            print(f'  compared {completed}/{len(tasks)}', flush=True)
    return errors


def _copy_case_images(output_directory: Path, cases: list[dict[str, object]]) -> None:
    images_directory = output_directory / 'images'
    images_directory.mkdir(parents=True, exist_ok=True)
    for case in cases:
        for result in (case['flat_result'], case['approximate_result']):
            source = Path(str(result['path']))
            destination = images_directory / str(result['file_name'])
            if not destination.exists():
                shutil.copy2(source, destination)


def _percentage(value: object) -> str:
    return 'n/a' if value is None else f'{float(value) * 100:.1f}%'


def _number(value: object) -> str:
    return 'n/a' if value is None else f'{float(value):.4f}'


def render_failure_report(
    summary: dict[str, dict[str, object]],
    cases: list[dict[str, object]],
    *,
    query_count: int,
    top_k: int,
    candidate_k: int,
    comparison_errors: list[str],
) -> str:
    rows = []
    for family in DEFAULT_INDEX_FAMILIES:
        metrics = summary[family]
        rows.append(
            f'''<tr><th>{escape(family)}</th>
            <td>{_percentage(metrics['exact_neighbor_recovery_at_k'])}</td>
            <td>{_percentage(metrics['flat_neighbor_coverage_at_candidate_k'])}</td>
            <td>{_percentage(metrics['reranked_recovery_at_k'])}</td>
            <td>{_percentage(metrics['reranking_gain'])}</td>
            <td>{_percentage(metrics['exhaustive_ivf_recovery_at_k'])}</td>
            <td>{_percentage(metrics['routing_gain'])}</td></tr>'''
        )

    failure_rows = []
    for family in DEFAULT_INDEX_FAMILIES:
        counts = summary[family]['failure_counts']
        total = sum(int(value) for value in counts.values())
        failure_rows.append(
            f'''<tr><th>{escape(family)}</th>
            <td>{counts.get('routing_omission', 0)}</td>
            <td>{counts.get('quantized_rank_displacement', 0)}</td>
            <td>{counts.get('severe_quantization_displacement', 0)}</td>
            <td>{counts.get('unexplained', 0)}</td><td>{total}</td></tr>'''
        )

    reconstruction_rows = []
    for family in COMPRESSED_FAMILIES:
        metrics = summary[family]['reconstruction']
        reconstruction_rows.append(
            f'''<tr><th>{escape(family)}</th>
            <td>{_number(metrics['mean_reconstruction_error'])}</td>
            <td>{_number(metrics['p95_reconstruction_error'])}</td>
            <td>{_number(metrics['mean_error_recovered_neighbors'])}</td>
            <td>{_number(metrics['mean_error_lost_neighbors'])}</td></tr>'''
        )

    cards = []
    for case in cases:
        comparison = case.get('comparison') or {}
        if comparison:
            visual_type = comparison.get(
                'visual_failure_type', comparison.get('failure_type', 'not judged')
            )
            comparison = {
                **comparison,
                'failure_type': f"{case.get('mechanical_cause', 'not recorded')} / {visual_type}",
            }
        flat_result = case['flat_result']
        approximate_result = case['approximate_result']
        cards.append(
            f'''<article class="case">
            <header><span>{escape(str(case['index_family']))}</span>
            <h3>{escape(str(case['query']['query']))}</h3></header>
            <div class="pair">
              <figure><img src="images/{escape(str(flat_result['file_name']))}" alt="">
              <figcaption>Flat top-1</figcaption></figure>
              <figure><img src="images/{escape(str(approximate_result['file_name']))}" alt="">
              <figcaption>{escape(str(case['index_family']))} top-1</figcaption></figure>
            </div>
            <p><strong>Preferred:</strong> {escape(str(comparison.get('preferred', 'not judged')))} ·
            <strong>Severity:</strong> {escape(str(comparison.get('severity', 'not judged')))} ·
            <strong>Type:</strong> {escape(str(comparison.get('failure_type', 'not judged')))}</p>
            <p>{escape(str(comparison.get('reason', '')))}</p></article>'''
        )

    warning = (
        f'<p class="warning">{len(comparison_errors)} VLM comparisons failed.</p>'
        if comparison_errors
        else ''
    )
    return f'''<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Index failure decomposition</title><style>
:root{{--paper:#f5f2eb;--card:#fff;--ink:#16211f;--muted:#65716d;--line:#ddd7cc;--accent:#a8432d}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--paper);color:var(--ink);font-family:Inter,system-ui,sans-serif}}
main{{width:min(1500px,calc(100% - 28px));margin:auto;padding:38px 0 70px}}h1{{font-size:clamp(2rem,5vw,4rem);margin:.25rem 0}}
.intro{{max-width:920px;color:var(--muted);line-height:1.6}}section{{margin-top:30px}}.table-wrap{{overflow:auto;background:var(--card);border:1px solid var(--line);border-radius:18px}}
table{{width:100%;border-collapse:collapse;min-width:900px}}th,td{{padding:14px;border-bottom:1px solid var(--line);text-align:right}}th:first-child{{text-align:left}}
thead th{{color:var(--muted);font-size:.75rem;text-transform:uppercase}}.cases{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}}
.case{{background:var(--card);border:1px solid var(--line);border-radius:18px;padding:16px}}.case header span{{color:var(--accent);text-transform:uppercase;font-size:.75rem}}
.case h3{{margin:.4rem 0 1rem}}.pair{{display:grid;grid-template-columns:1fr 1fr;gap:10px}}figure{{margin:0}}figure img{{width:100%;aspect-ratio:4/3;object-fit:cover;border-radius:10px;background:#ddd}}
figcaption{{padding-top:5px;color:var(--muted)}}.case p{{line-height:1.5;color:var(--muted)}}.definitions{{background:var(--card);border:1px solid var(--line);border-radius:18px;padding:22px;line-height:1.6}}
.warning{{color:var(--accent)}}@media(max-width:800px){{.cases{{grid-template-columns:1fr}}}}
</style></head><body><main>
<p>Phase 3 · index failure decomposition</p><h1>Why compressed indexes lose Flat neighbours</h1>
<p class="intro">Measured over {query_count} fixed caption queries. Flat supplies the exact top-{top_k}. Each approximate index contributes a top-{candidate_k} candidate pool, which is reranked with original vectors. IVF indexes are also searched across all 128 lists. The VLM audit contains selected examples and is not a population estimate.</p>{warning}
<section><h2>Recovery decomposition</h2><div class="table-wrap"><table><thead><tr><th>Index</th><th>Exact-neighbour recovery@{top_k}</th><th>Flat-neighbour coverage@{candidate_k}</th><th>Recovery after exact reranking</th><th>Reranking gain</th><th>Recovery after exhaustive IVF</th><th>Top-5 improvement from searching all IVF clusters</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div></section>
<section><h2>Mechanical failure counts relative to Flat</h2><p class="intro">Flat top-{top_k} is the reference. Every count below records a Flat neighbour that an approximate index failed to return in its own top-{top_k}.</p><div class="table-wrap"><table><thead><tr><th>Index</th><th>Routing omissions</th><th>Quantized rank displacement</th><th>Severe quantization displacement</th><th>Unexplained</th><th>Total lost neighbours</th></tr></thead><tbody>{''.join(failure_rows)}</tbody></table></div></section>
<section class="definitions"><h2>Metric definitions in one line</h2>
<p><strong>Exact-neighbour recovery</strong> — Flat top-{top_k} images also found in the index top-{top_k}, divided by {top_k}.</p>
<p><strong>Flat-neighbour coverage</strong> — Flat top-{top_k} images found anywhere in the index top-{candidate_k}, divided by {top_k}.</p>
<p><strong>Recovery after exact reranking</strong> — The index top-{candidate_k} rescored with original vectors, then compared with Flat top-{top_k}.</p>
<p><strong>Reranking gain</strong> — Recovery after exact reranking minus the index's original recovery.</p>
<p><strong>Recovery after exhaustive IVF</strong> — Flat-neighbour recovery after searching all IVF clusters instead of the normal subset.</p>
<p><strong>Routing gain</strong> — Exhaustive IVF recovery minus normal IVF recovery.</p>
<p><strong>Routing omission</strong> — A Flat neighbour absent from normal IVF candidates but found when all IVF clusters are searched.</p>
<p><strong>Quantized rank displacement</strong> — A Flat neighbour present in the approximate candidate pool but restored by exact reranking.</p>
<p><strong>Severe quantization displacement</strong> — A Flat neighbour absent even from the approximate candidate pool.</p>
<p><strong>Total lost neighbours</strong> — Flat top-{top_k} neighbours missing from the index top-{top_k}.</p>
<p><strong>Reconstruction error</strong> — Distance between each original vector and the vector reconstructed from its compressed code.</p>
<p><strong>VLM grade</strong> — The VLM's visual match score for the approximate image: 2 high, 1 close, 0 irrelevant.</p>
</section>
<section><h2>Reconstruction error</h2><div class="table-wrap"><table><thead><tr><th>Index</th><th>Mean error</th><th>P95 error</th><th>Recovered-neighbour error</th><th>Lost-neighbour error</th></tr></thead><tbody>{''.join(reconstruction_rows)}</tbody></table></div></section>
<section><h2>VLM comparison audit</h2><div class="cases">{''.join(cards)}</div></section>
<section class="definitions"><h2>How every quantity is measured</h2>
<h3>Recovery decomposition</h3>
<p><strong>Exact-neighbour recovery@{top_k}</strong> — Flat provides five reference images for each caption. We count how many of those same five appear in the index's first five results, divide by five, and average across all {query_count} captions.</p>
<p><strong>Flat-neighbour coverage@{candidate_k}</strong> — We count how many of Flat's five reference images appear anywhere in the index's first {candidate_k} results, divide by five, and average across captions. This tells us whether the correct candidates exist deeper in the list.</p>
<p><strong>Recovery after exact reranking</strong> — We take the index's first {candidate_k} candidates, score them again using the original uncompressed vectors, and measure recovery@{top_k} again. Higher recovery means compression found useful candidates but ordered them incorrectly.</p>
<p><strong>Reranking gain</strong> — Recovery after exact reranking minus the original exact-neighbour recovery@{top_k}. For example, a gain of 50 percentage points means exact rescoring restored half of the five reference positions on average.</p>
<p><strong>Recovery after exhaustive IVF</strong> — IVF normally searches 32 of its 128 clusters. Here it searches all 128 clusters, and we again count how many Flat top-{top_k} images appear in the first {top_k} results.</p>
<p><strong>Top-{top_k} improvement from searching all IVF clusters</strong> — IVF places images into 128 groups. Normal search checks only 32 groups; the exhaustive search checks all 128. This number is the exhaustive top-{top_k} recovery minus the normal top-{top_k} recovery. A positive value means checking every group improved the first {top_k} results. Zero means it did not improve the first {top_k}, although it may still have found useful images deeper in the top-{candidate_k} list.</p>

<h3>Mechanical failure counts</h3>
<p>There are {query_count * top_k:,} Flat reference-neighbour positions in total: {query_count} captions multiplied by {top_k} neighbours. Each Flat neighbour missing from an index's top-{top_k} receives one label.</p>
<p><strong>Routing omission</strong> — The missing Flat neighbour is absent from the normal top-{candidate_k}, but appears when IVF searches all 128 clusters. The normal 32-cluster search did not visit enough of the index.</p>
<p><strong>Quantized rank displacement</strong> — The missing Flat neighbour is already present within the approximate top-{candidate_k}, and exact rescoring moves it back into the top-{top_k}. Compression changed its score enough to rank it too low.</p>
<p><strong>Severe quantization displacement</strong> — The missing Flat neighbour is not found even within the approximate top-{candidate_k}. Compression pushed it deeper than position {candidate_k}.</p>
<p><strong>Unexplained</strong> — The neighbour is missing, but the previous rules do not identify a single cause.</p>
<p><strong>Total lost neighbours</strong> — The number of Flat top-{top_k} neighbour positions not reproduced by the index. It equals {query_count * top_k:,} minus the number recovered.</p>

<h3>Reconstruction error</h3>
<p><strong>Reconstruction error</strong> — For each of the 5,000 stored image vectors, FAISS reconstructs an approximate vector from its compressed code. We calculate the straight-line distance between the original and reconstructed vectors. Lower is better.</p>
<p><strong>Mean error</strong> — The average reconstruction error across all 5,000 indexed images.</p>
<p><strong>P95 error</strong> — Ninety-five percent of indexed images have reconstruction error at or below this value; only the worst five percent are higher.</p>
<p><strong>Recovered-neighbour error</strong> — The average reconstruction error of Flat reference neighbours that the compressed index retained in its top-{top_k}.</p>
<p><strong>Lost-neighbour error</strong> — The average reconstruction error of Flat reference neighbours that the compressed index did not retain in its top-{top_k}. If this is higher than recovered-neighbour error, heavily distorted vectors are lost more often.</p>

<h3>VLM comparison audit</h3>
<p><strong>Preferred</strong> — The VLM chooses whether the Flat top-1 image, approximate-index top-1 image, or both equally well match the caption.</p>
<p><strong>Severity</strong> — Harmless means both images are acceptable; minor means the approximate image is somewhat worse; major means it misses an important part of the caption.</p>
<p><strong>Type</strong> — The main visible difference: object, action, attribute, count, spatial relation, surrounding context, fine detail, or other.</p>
<p><strong>Important:</strong> these 60 examples were deliberately selected from top-1 disagreements. Their percentages describe the audit examples only and must not be treated as failure rates over all {query_count} captions.</p></section>
</main></body></html>'''


def run_failure_decomposition(
    *,
    query_manifest_path: str | Path = DEFAULT_QUERY_MANIFEST,
    build_summary_path: str | Path = DEFAULT_BUILD_SUMMARY,
    output_directory: str | Path = DEFAULT_OUTPUT,
    query_set: str = 'q1000',
    top_k: int = 5,
    candidate_k: int = 50,
    cases_per_family: int = 20,
    seed: int = 17,
    semantic_judge: object | None = None,
    judge_concurrency: int = 5,
    model_name: str = 'openai/clip-vit-base-patch32',
    device: str = 'auto',
) -> dict[str, object]:
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    manifest, queries = _load_queries(Path(query_manifest_path), query_set)
    build_summary = json.loads(Path(build_summary_path).read_text(encoding='utf-8'))
    build_by_family = {
        str(index['index_family']): index for index in build_summary['indexes']
    }
    bundles = {
        family: load_index_bundle(build_by_family[family]['bundle_directory'])
        for family in DEFAULT_INDEX_FAMILIES
    }
    if str(bundles['flat'].manifest['embedding_model']) != model_name:
        raise ValueError('text model does not match saved index model')

    original_vectors = np.load(bundles['flat'].bundle_dir / 'embeddings.npy')
    row_by_image_id = {
        int(row.image_id): int(row.row_index)
        for row in bundles['flat'].items.itertuples(index=False)
    }
    query_vectors = _encode_captions(
        [str(query['query']) for query in queries],
        model_name=model_name,
        device=device,
    )

    family_records: dict[str, list[dict[str, object]]] = {
        family: [] for family in DEFAULT_INDEX_FAMILIES
    }
    failure_counts = {family: Counter() for family in DEFAULT_INDEX_FAMILIES}
    recovered_rows = {family: [] for family in COMPRESSED_FAMILIES}
    lost_rows = {family: [] for family in COMPRESSED_FAMILIES}
    disagreements = {family: [] for family in COMPRESSED_FAMILIES}

    for query_number, (query, query_vector) in enumerate(
        zip(queries, query_vectors, strict=True), start=1
    ):
        flat_results = search_index_bundle(
            bundles['flat'], query_vector, top_k=top_k
        )
        flat_ids = _result_ids(flat_results)
        for family in DEFAULT_INDEX_FAMILIES:
            normal_results = search_index_bundle(
                bundles[family], query_vector, top_k=candidate_k
            )
            normal_ids = _result_ids(normal_results)
            normal_top_ids = normal_ids[:top_k]
            reranked_ids = _exact_rerank(
                normal_results,
                query_vector,
                original_vectors=original_vectors,
                row_by_image_id=row_by_image_id,
                top_k=top_k,
            )
            exhaustive_results = normal_results
            if family in IVF_FAMILIES:
                _set_nprobe(bundles[family].index, 128)
                exhaustive_results = search_index_bundle(
                    bundles[family], query_vector, top_k=candidate_k
                )
                _set_nprobe(bundles[family].index, 32)
            exhaustive_ids = _result_ids(exhaustive_results)
            exhaustive_top_ids = exhaustive_ids[:top_k]

            labels = []
            for target_image_id in flat_ids:
                label = classify_lost_neighbor(
                    family=family,
                    target_image_id=target_image_id,
                    normal_top_k_ids=normal_top_ids,
                    normal_candidate_ids=normal_ids,
                    reranked_top_k_ids=reranked_ids,
                    exhaustive_candidate_ids=exhaustive_ids,
                )
                if label is not None:
                    failure_counts[family][label] += 1
                    labels.append(
                        {'target_image_id': target_image_id, 'label': label}
                    )
                if family in COMPRESSED_FAMILIES:
                    row = row_by_image_id[target_image_id]
                    if target_image_id in normal_top_ids:
                        recovered_rows[family].append(row)
                    else:
                        lost_rows[family].append(row)

            family_records[family].append(
                {
                    'query_id': query['id'],
                    'exact_neighbor_recovery_at_k': (
                        len(set(normal_top_ids) & set(flat_ids)) / top_k
                    ),
                    'flat_neighbor_coverage_at_candidate_k': (
                        len(set(normal_ids) & set(flat_ids)) / top_k
                    ),
                    'reranked_recovery_at_k': (
                        len(set(reranked_ids) & set(flat_ids)) / top_k
                    ),
                    'exhaustive_ivf_recovery_at_k': (
                        len(set(exhaustive_top_ids) & set(flat_ids)) / top_k
                    ),
                    'failures': labels,
                }
            )
            if family in COMPRESSED_FAMILIES and normal_top_ids[0] != flat_ids[0]:
                top1_mechanical_cause = classify_lost_neighbor(
                    family=family,
                    target_image_id=flat_ids[0],
                    normal_top_k_ids=normal_top_ids,
                    normal_candidate_ids=normal_ids,
                    reranked_top_k_ids=reranked_ids,
                    exhaustive_candidate_ids=exhaustive_ids,
                ) or 'unexplained'
                disagreements[family].append(
                    {
                        'query': query,
                        'index_family': family,
                        'flat_result': flat_results[0],
                        'approximate_result': normal_results[0],
                        'mechanical_cause': top1_mechanical_cause,
                    }
                )
        if query_number % 100 == 0 or query_number == len(queries):
            print(f'  analyzed {query_number}/{len(queries)} queries', flush=True)

    summary: dict[str, dict[str, object]] = {}
    for family in DEFAULT_INDEX_FAMILIES:
        records = family_records[family]
        mean = lambda key: statistics.mean(float(record[key]) for record in records)
        recovery = mean('exact_neighbor_recovery_at_k')
        reranked = mean('reranked_recovery_at_k')
        exhaustive = mean('exhaustive_ivf_recovery_at_k')
        summary[family] = {
            'query_count': len(records),
            'exact_neighbor_recovery_at_k': recovery,
            'flat_neighbor_coverage_at_candidate_k': mean(
                'flat_neighbor_coverage_at_candidate_k'
            ),
            'reranked_recovery_at_k': reranked,
            'reranking_gain': reranked - recovery,
            'exhaustive_ivf_recovery_at_k': exhaustive,
            'routing_gain': exhaustive - recovery if family in IVF_FAMILIES else 0.0,
            'failure_counts': dict(failure_counts[family]),
            'reconstruction': None,
        }

    for family in COMPRESSED_FAMILIES:
        summary[family]['reconstruction'] = _reconstruction_summary(
            bundles[family],
            original_vectors,
            recovered_rows=recovered_rows[family],
            lost_rows=lost_rows[family],
        )

    vlm_cases = _select_vlm_cases(
        disagreements,
        cases_per_family=cases_per_family,
        seed=seed,
    )
    cache_path = output_directory / 'comparison-cache.json'
    comparison_errors: list[str] = []
    if semantic_judge is not None:
        comparison_errors = asyncio.run(
            _compare_cases(
                vlm_cases,
                semantic_judge,
                cache_path=cache_path,
                concurrency=judge_concurrency,
            )
        )
    _copy_case_images(output_directory, vlm_cases)

    cases_payload = {
        'configuration': {
            'manifest_id': manifest['manifest_id'],
            'query_set': query_set,
            'query_count': len(queries),
            'top_k': top_k,
            'candidate_k': candidate_k,
            'normal_nprobe': 32,
            'exhaustive_nprobe': 128,
            'seed': seed,
        },
        'comparison_errors': comparison_errors,
        'mechanical_records': family_records,
        'vlm_cases': vlm_cases,
    }
    _write_json(output_directory / 'summary.json', summary)
    _write_json(output_directory / 'cases.json', cases_payload)
    (output_directory / 'report.html').write_text(
        render_failure_report(
            summary,
            vlm_cases,
            query_count=len(queries),
            top_k=top_k,
            candidate_k=candidate_k,
            comparison_errors=comparison_errors,
        ),
        encoding='utf-8',
    )
    return {
        'summary': summary,
        'vlm_case_count': len(vlm_cases),
        'comparison_errors': comparison_errors,
        'report_path': str(output_directory / 'report.html'),
        'cases_path': str(output_directory / 'cases.json'),
        'summary_path': str(output_directory / 'summary.json'),
        'cache_path': str(cache_path),
    }
