from __future__ import annotations

import argparse
import json
from pathlib import Path

from multimodal_rag_failure_atlas.benchmark_runner import run_hard_query_benchmark
from multimodal_rag_failure_atlas.caption_generation import (
    LocalImageGenerator,
    generate_query,
    run_generation_benchmark,
)
from multimodal_rag_failure_atlas.indexing.faiss_bundles import Phase2AIndexSpec, build_phase2a_index_bundle, build_phase2a_index_suite
from multimodal_rag_failure_atlas.experiment import (
    DEFAULT_ANNOTATIONS,
    DEFAULT_IMAGES,
    DEFAULT_MODEL,
    ImageSearch,
)
from multimodal_rag_failure_atlas.failure_decomposition import (
    DEFAULT_OUTPUT as DEFAULT_FAILURE_OUTPUT,
    run_failure_decomposition,
)
from multimodal_rag_failure_atlas.generation_failure_analysis import (
    analyze_generation_failures,
)
from multimodal_rag_failure_atlas.index_build import run_frozen_index_build
from multimodal_rag_failure_atlas.index_benchmark import (
    DEFAULT_FROZEN_INDEX_CONFIG,
    run_index_benchmark,
)
from multimodal_rag_failure_atlas.judge import build_semantic_judge
from multimodal_rag_failure_atlas.judge_audit import run_judge_audit
from multimodal_rag_failure_atlas.query_manifest import (
    DEFAULT_INDEX_ITEMS,
    DEFAULT_QUERY_MANIFEST,
    build_nested_caption_manifest,
)
from multimodal_rag_failure_atlas.retrieval_generation_link import (
    DEFAULT_GENERATION_RESULTS,
    DEFAULT_OUTPUT as DEFAULT_LINK_OUTPUT,
    run_retrieval_generation_link,
)
from multimodal_rag_failure_atlas.scaled_evaluation import (
    DEFAULT_BUILD_SUMMARY,
    DEFAULT_OUTPUT_ROOT,
    run_scaled_evaluation,
)


def _add_common_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument('--annotations', type=Path, default=DEFAULT_ANNOTATIONS)
    parser.add_argument('--images', type=Path, default=DEFAULT_IMAGES)
    parser.add_argument('--sample-size', type=int, default=100)
    parser.add_argument('--seed', type=int, default=17)
    parser.add_argument('--model', default=DEFAULT_MODEL)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--judge-model', default=None)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog='mmra')
    commands = parser.add_subparsers(dest='command', required=True)

    search_parser = commands.add_parser('search')
    search_parser.add_argument('caption')
    search_parser.add_argument('--top-k', type=int, default=5)
    _add_common_arguments(search_parser)

    evaluate_parser = commands.add_parser('evaluate')
    evaluate_parser.add_argument('--output', type=Path, default=Path('outputs'))
    evaluate_parser.add_argument('--similarity-batch-size', type=int, default=256)
    _add_common_arguments(evaluate_parser)
    evaluate_parser.set_defaults(sample_size=5000)

    web_parser = commands.add_parser('web')
    web_parser.add_argument('--top-k', type=int, default=5)
    web_parser.add_argument('--host', default='127.0.0.1')
    web_parser.add_argument('--port', type=int, default=7860)
    _add_common_arguments(web_parser)

    compare_web_parser = commands.add_parser('compare-web')
    compare_web_parser.add_argument(
        '--build-summary',
        type=Path,
        default=DEFAULT_BUILD_SUMMARY,
    )
    compare_web_parser.add_argument('--top-k', type=int, default=5)
    compare_web_parser.add_argument('--host', default='127.0.0.1')
    compare_web_parser.add_argument('--port', type=int, default=7860)
    compare_web_parser.add_argument('--model', default=DEFAULT_MODEL)
    compare_web_parser.add_argument('--device', default='auto')
    compare_web_parser.add_argument('--judge-model', default=None)
    compare_web_parser.add_argument(
        '--failure-output',
        type=Path,
        default=Path('outputs/phase3/failure-atlas-q1000'),
    )

    benchmark_parser = commands.add_parser('benchmark')
    benchmark_parser.add_argument('--queries', type=Path, default=None)
    benchmark_parser.add_argument('--output', type=Path, default=Path('outputs/phase2'))
    benchmark_parser.add_argument('--top-k', type=int, default=5)
    benchmark_parser.add_argument('--limit', type=int, default=None)
    _add_common_arguments(benchmark_parser)

    index_parser = commands.add_parser('index')
    index_parser.add_argument('--output', type=Path, default=Path('outputs/phase2a'))
    index_parser.add_argument('--index-family', choices=('flat', 'ivf-flat', 'pq', 'opq', 'ivf-pq'), default='flat')
    index_parser.add_argument('--backend', choices=('auto', 'cpu', 'gpu'), default='auto')
    index_parser.add_argument('--nlist', type=int, default=4096)
    index_parser.add_argument('--m', type=int, default=32)
    index_parser.add_argument('--nbits', type=int, default=8)
    index_parser.add_argument('--opq-dim', type=int, default=None)
    index_parser.add_argument('--nprobe', type=int, default=32)
    index_parser.add_argument('--training-sample-size', type=int, default=None)
    _add_common_arguments(index_parser)
    index_parser.set_defaults(sample_size=0)

    index_suite_parser = commands.add_parser('index-suite')
    index_suite_parser.add_argument('--output', type=Path, default=Path('outputs/phase2a'))
    index_suite_parser.add_argument(
        '--families',
        nargs='+',
        choices=('flat', 'ivf-flat', 'pq', 'opq', 'ivf-pq'),
        default=['flat', 'ivf-flat', 'pq', 'opq', 'ivf-pq'],
    )
    index_suite_parser.add_argument('--backend', choices=('auto', 'cpu', 'gpu'), default='auto')
    index_suite_parser.add_argument('--nlist', type=int, default=4096)
    index_suite_parser.add_argument('--m', type=int, default=32)
    index_suite_parser.add_argument('--nbits', type=int, default=8)
    index_suite_parser.add_argument('--opq-dim', type=int, default=None)
    index_suite_parser.add_argument('--nprobe', type=int, default=32)
    index_suite_parser.add_argument('--training-sample-size', type=int, default=None)
    _add_common_arguments(index_suite_parser)
    index_suite_parser.set_defaults(sample_size=0)

    index_benchmark_parser = commands.add_parser('index-benchmark')
    index_benchmark_parser.add_argument('--queries', type=Path, default=Path('data/benchmarks/queries.json'))
    index_benchmark_parser.add_argument('--output', type=Path, default=Path('outputs/phase2/index-comparison'))
    index_benchmark_parser.add_argument('--top-k', type=int, default=5)
    index_benchmark_parser.add_argument('--limit', type=int, default=15)
    index_benchmark_parser.add_argument('--judge-batch-size', type=int, default=10)
    index_benchmark_parser.add_argument('--judge-concurrency', type=int, default=5)
    index_benchmark_parser.add_argument(
        '--index-config',
        type=Path,
        default=DEFAULT_FROZEN_INDEX_CONFIG,
    )
    _add_common_arguments(index_benchmark_parser)
    index_benchmark_parser.set_defaults(sample_size=5000)

    build_indexes_parser = commands.add_parser('build-indexes')
    build_indexes_parser.add_argument(
        '--output',
        type=Path,
        default=Path('outputs/phase2/index-build-v1'),
    )
    build_indexes_parser.add_argument(
        '--index-config',
        type=Path,
        default=DEFAULT_FROZEN_INDEX_CONFIG,
    )
    build_indexes_parser.add_argument('--parallel-workers', type=int, default=5)
    _add_common_arguments(build_indexes_parser)
    build_indexes_parser.set_defaults(sample_size=5000)

    judge_audit_parser = commands.add_parser('judge-audit')
    judge_audit_parser.add_argument(
        '--benchmark',
        type=Path,
        default=Path('outputs/phase2/index-comparison/results.json'),
    )
    judge_audit_parser.add_argument(
        '--output',
        type=Path,
        default=Path('outputs/phase3/judge-audit'),
    )
    judge_audit_parser.add_argument('--limit', type=int, default=25)
    judge_audit_parser.add_argument('--judge-model', default=None)

    query_manifest_parser = commands.add_parser('build-query-manifest')
    query_manifest_parser.add_argument(
        '--annotations',
        type=Path,
        default=DEFAULT_ANNOTATIONS,
    )
    query_manifest_parser.add_argument(
        '--index-items',
        type=Path,
        default=DEFAULT_INDEX_ITEMS,
    )
    query_manifest_parser.add_argument(
        '--output',
        type=Path,
        default=DEFAULT_QUERY_MANIFEST,
    )
    query_manifest_parser.add_argument('--seed', type=int, default=17)

    scaled_parser = commands.add_parser('scaled-evaluate')
    scaled_parser.add_argument(
        '--query-manifest',
        type=Path,
        default=DEFAULT_QUERY_MANIFEST,
    )
    scaled_parser.add_argument(
        '--query-set',
        choices=('q50', 'q100', 'q1000'),
        default='q50',
    )
    scaled_parser.add_argument(
        '--build-summary',
        type=Path,
        default=DEFAULT_BUILD_SUMMARY,
    )
    scaled_parser.add_argument(
        '--output',
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
    )
    scaled_parser.add_argument('--top-k', type=int, default=5)
    scaled_parser.add_argument('--bootstrap-resamples', type=int, default=1000)
    scaled_parser.add_argument('--seed', type=int, default=17)
    scaled_parser.add_argument('--judge-concurrency', type=int, default=10)
    scaled_parser.add_argument('--judge-model', default=None)
    scaled_parser.add_argument('--skip-judge', action='store_true')
    scaled_parser.add_argument('--model', default=DEFAULT_MODEL)
    scaled_parser.add_argument('--device', default='auto')

    failure_parser = commands.add_parser('analyze-index-failures')
    failure_parser.add_argument(
        '--query-manifest',
        type=Path,
        default=DEFAULT_QUERY_MANIFEST,
    )
    failure_parser.add_argument(
        '--build-summary',
        type=Path,
        default=DEFAULT_BUILD_SUMMARY,
    )
    failure_parser.add_argument(
        '--output',
        type=Path,
        default=DEFAULT_FAILURE_OUTPUT,
    )
    failure_parser.add_argument('--query-set', default='q1000')
    failure_parser.add_argument('--top-k', type=int, default=5)
    failure_parser.add_argument('--candidate-k', type=int, default=50)
    failure_parser.add_argument('--vlm-cases-per-index', type=int, default=20)
    failure_parser.add_argument('--seed', type=int, default=17)
    failure_parser.add_argument('--judge-concurrency', type=int, default=5)
    failure_parser.add_argument('--judge-model', default=None)
    failure_parser.add_argument('--skip-vlm', action='store_true')
    failure_parser.add_argument('--model', default=DEFAULT_MODEL)
    failure_parser.add_argument('--device', default='auto')

    generate_parser = commands.add_parser('generate')
    generate_parser.add_argument('query')
    generate_parser.add_argument('--build-summary', type=Path, default=DEFAULT_BUILD_SUMMARY)
    generate_parser.add_argument('--output', type=Path, default=Path('outputs/phase4/live-generation'))
    generate_parser.add_argument('--top-k', type=int, default=5)
    generate_parser.add_argument('--seed', type=int, default=17)
    generate_parser.add_argument('--model', default=DEFAULT_MODEL)
    generate_parser.add_argument('--device', default='auto')
    generate_parser.add_argument('--judge-model', default=None)
    generate_parser.add_argument('--skip-judge', action='store_true')

    generation_benchmark_parser = commands.add_parser('generate-benchmark')
    generation_benchmark_parser.add_argument(
        '--queries', type=Path, default=Path('data/benchmarks/queries.json')
    )
    generation_benchmark_parser.add_argument(
        '--build-summary', type=Path, default=DEFAULT_BUILD_SUMMARY
    )
    generation_benchmark_parser.add_argument(
        '--output', type=Path, default=Path('outputs/phase4/caption-generation-v1')
    )
    generation_benchmark_parser.add_argument('--top-k', type=int, default=5)
    generation_benchmark_parser.add_argument('--limit', type=int, default=20)
    generation_benchmark_parser.add_argument('--seed', type=int, default=17)
    generation_benchmark_parser.add_argument('--model', default=DEFAULT_MODEL)
    generation_benchmark_parser.add_argument('--device', default='auto')
    generation_benchmark_parser.add_argument('--judge-model', default=None)
    generation_benchmark_parser.add_argument('--skip-judge', action='store_true')

    generation_failure_parser = commands.add_parser('analyze-generation-failures')
    generation_failure_parser.add_argument(
        '--results',
        type=Path,
        default=Path('outputs/phase4/caption-generation-q10/results.json'),
    )
    generation_failure_parser.add_argument(
        '--output',
        type=Path,
        default=Path('outputs/phase4/caption-generation-q10'),
    )
    generation_failure_parser.add_argument('--cases-per-index', type=int, default=3)
    generation_failure_parser.add_argument('--judge-model', default=None)

    link_parser = commands.add_parser('link-evaluate')
    link_parser.add_argument('--queries', type=Path, default=Path('data/benchmarks/queries.json'))
    link_parser.add_argument('--generation-results', type=Path, default=DEFAULT_GENERATION_RESULTS)
    link_parser.add_argument('--build-summary', type=Path, default=DEFAULT_BUILD_SUMMARY)
    link_parser.add_argument('--output', type=Path, default=DEFAULT_LINK_OUTPUT)
    link_parser.add_argument('--top-k', type=int, default=5)
    link_parser.add_argument('--candidate-k', type=int, default=50)
    link_parser.add_argument('--limit', type=int, default=10)
    link_parser.add_argument('--judge-concurrency', type=int, default=5)
    link_parser.add_argument('--judge-model', default=None)
    link_parser.add_argument('--skip-vlm', action='store_true')
    link_parser.add_argument('--model', default=DEFAULT_MODEL)
    link_parser.add_argument('--device', default='auto')
    return parser


def main() -> None:
    args = build_parser().parse_args()

    if args.command == 'build-query-manifest':
        manifest = build_nested_caption_manifest(
            annotations_path=args.annotations,
            index_items_path=args.index_items,
            output_path=args.output,
            seed=args.seed,
        )
        counts = {
            name: details['count']
            for name, details in manifest['query_sets'].items()
        }
        print(
            json.dumps(
                {'output': str(args.output), 'query_sets': counts},
                indent=2,
            )
        )
        return

    if args.command == 'scaled-evaluate':
        scaled_judge = (
            None if args.skip_judge else build_semantic_judge(args.judge_model)
        )
        run = run_scaled_evaluation(
            query_manifest_path=args.query_manifest,
            query_set=args.query_set,
            build_summary_path=args.build_summary,
            output_root=args.output,
            top_k=args.top_k,
            bootstrap_resamples=args.bootstrap_resamples,
            bootstrap_seed=args.seed,
            judge_concurrency=args.judge_concurrency,
            semantic_judge=scaled_judge,
            model_name=args.model,
            device=args.device,
        )
        print(json.dumps(run.summary, indent=2))
        print(f'Report: {run.report_path}')
        print(f'Results: {run.results_path}')
        print(f'Judgment cache: {run.cache_path}')
        return

    if args.command == 'analyze-index-failures':
        failure_judge = (
            None if args.skip_vlm else build_semantic_judge(args.judge_model)
        )
        if failure_judge is None and not args.skip_vlm:
            raise RuntimeError(
                'OPENAI_API_KEY is required unless --skip-vlm is supplied'
            )
        result = run_failure_decomposition(
            query_manifest_path=args.query_manifest,
            build_summary_path=args.build_summary,
            output_directory=args.output,
            query_set=args.query_set,
            top_k=args.top_k,
            candidate_k=args.candidate_k,
            cases_per_family=args.vlm_cases_per_index,
            seed=args.seed,
            semantic_judge=failure_judge,
            judge_concurrency=args.judge_concurrency,
            model_name=args.model,
            device=args.device,
        )
        print(json.dumps(result['summary'], indent=2))
        print(f"Report: {result['report_path']}")
        print(f"Cases: {result['cases_path']}")
        print(f"Comparison cache: {result['cache_path']}")
        return

    if args.command == 'analyze-generation-failures':
        failure_judge = build_semantic_judge(args.judge_model)
        if failure_judge is None:
            raise RuntimeError(
                'OPENAI_API_KEY is required for analyze-generation-failures'
            )
        result = analyze_generation_failures(
            results_path=args.results,
            output_directory=args.output,
            judge=failure_judge,
            cases_per_index=args.cases_per_index,
        )
        print(json.dumps(result, indent=2))
        return

    if args.command == 'link-evaluate':
        from multimodal_rag_failure_atlas.comparison_web import SavedIndexComparison

        link_judge = None if args.skip_vlm else build_semantic_judge(args.judge_model)
        if link_judge is None and not args.skip_vlm:
            raise RuntimeError('OPENAI_API_KEY is required unless --skip-vlm is supplied')
        comparison = SavedIndexComparison(
            build_summary_path=args.build_summary,
            model_name=args.model,
            device=args.device,
        )
        result = run_retrieval_generation_link(
            comparison=comparison,
            queries_path=args.queries,
            generation_results_path=args.generation_results,
            output_directory=args.output,
            top_k=args.top_k,
            candidate_k=args.candidate_k,
            limit=args.limit,
            semantic_judge=link_judge,
            judge_concurrency=args.judge_concurrency,
        )
        print(json.dumps(result, indent=2))
        print(f'Report: {result["report_path"]}')
        return

    if args.command in {'generate', 'generate-benchmark'}:
        from multimodal_rag_failure_atlas.comparison_web import SavedIndexComparison

        generation_judge = (
            None if args.skip_judge else build_semantic_judge(args.judge_model)
        )
        if generation_judge is None and not args.skip_judge:
            raise RuntimeError(
                'OPENAI_API_KEY is required unless --skip-judge is supplied'
            )
        comparison = SavedIndexComparison(
            build_summary_path=args.build_summary,
            model_name=args.model,
            device=args.device,
        )
        local_generator = LocalImageGenerator(device=args.device)
        if args.command == 'generate':
            records = generate_query(
                comparison=comparison,
                query=args.query,
                output_directory=args.output,
                top_k=args.top_k,
                seed=args.seed,
                generator=local_generator,
                judge=generation_judge,
            )
            output_path = args.output / 'results.json'
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(json.dumps(records, indent=2), encoding='utf-8')
            print(json.dumps({'result_count': len(records), 'results_path': str(output_path)}, indent=2))
        else:
            run = run_generation_benchmark(
                comparison=comparison,
                queries_path=args.queries,
                output_directory=args.output,
                top_k=args.top_k,
                limit=args.limit,
                seed=args.seed,
                generator=local_generator,
                judge=generation_judge,
            )
            print(json.dumps(run, indent=2))
        return

    if args.command == 'compare-web':
        from multimodal_rag_failure_atlas.comparison_web import (
            launch_comparison_web,
        )

        launch_comparison_web(
            build_summary_path=args.build_summary,
            default_top_k=args.top_k,
            host=args.host,
            port=args.port,
            semantic_judge=build_semantic_judge(args.judge_model),
            model_name=args.model,
            device=args.device,
            failure_output_path=args.failure_output,
        )
        return

    semantic_judge = build_semantic_judge(args.judge_model)

    if args.command == 'judge-audit':
        if semantic_judge is None:
            raise RuntimeError('OPENAI_API_KEY is required for judge-audit')
        run = run_judge_audit(
            benchmark_path=args.benchmark,
            output_directory=args.output,
            semantic_judge=semantic_judge,
            limit=args.limit,
        )
        print(json.dumps(run.summary, indent=2))
        print(f'Report: {run.report_path}')
        print(f'CSV: {run.csv_path}')
        return
    engine = ImageSearch(
        annotations_path=args.annotations,
        images_directory=args.images,
        sample_size=args.sample_size,
        seed=args.seed,
        model_name=args.model,
        device=args.device,
    )

    if args.command == 'search':
        results = engine.search(args.caption, top_k=args.top_k)
        if semantic_judge is not None:
            try:
                results = semantic_judge.judge(args.caption, results)
            except Exception as error:
                print(f'Semantic judge unavailable: {error}')
        for rank, result in enumerate(results, start=1):
            file_name = result['file_name']
            score = float(result['score'])
            if result.get('semantic_grade') is None:
                print(f'{rank}. {file_name} similarity={score:.4f}')
            else:
                label = str(result['semantic_label'])
                grade = int(result['semantic_grade'])
                print(
                    f'{rank}. {file_name} similarity={score:.4f} semantic={grade} {label}'
                )
    elif args.command == 'evaluate':
        metrics = engine.evaluate(
            args.output,
            similarity_batch_size=args.similarity_batch_size,
            semantic_judge=semantic_judge,
        )
        print(json.dumps(metrics, indent=2))
        print(f'Outputs: {args.output}')
    elif args.command == 'web':
        from multimodal_rag_failure_atlas.web import launch_web

        launch_web(
            engine,
            default_top_k=args.top_k,
            host=args.host,
            port=args.port,
            semantic_judge=semantic_judge,
        )
    elif args.command == 'benchmark':
        run = run_hard_query_benchmark(
            engine,
            queries_path=args.queries,
            output_directory=args.output,
            top_k=args.top_k,
            limit=args.limit,
            semantic_judge=semantic_judge,
        )
        print(json.dumps(run.summary, indent=2))
        print(f'Report: {run.report_path}')
        print(f'CSV: {run.results_path}')
        print(f'JSON: {run.json_path}')
    elif args.command == 'build-indexes':
        run = run_frozen_index_build(
            engine,
            config_path=args.index_config,
            output_directory=args.output,
            parallel_workers=args.parallel_workers,
        )
        print(json.dumps(run.summary, indent=2))
        print(f'Report: {run.report_path}')
        print(f'Summary: {run.summary_path}')
    elif args.command == 'index-benchmark':
        run = run_index_benchmark(
            engine,
            queries_path=args.queries,
            output_directory=args.output,
            top_k=args.top_k,
            limit=args.limit,
            semantic_judge=semantic_judge,
            judge_batch_size=args.judge_batch_size,
            judge_concurrency=args.judge_concurrency,
            index_config_path=args.index_config,
        )
        print(json.dumps(run.summary, indent=2))
        print(f'Report: {run.report_path}')
        print(f'Results: {run.results_path}')
    elif args.command == 'index':
        spec = Phase2AIndexSpec(
            index_family=args.index_family,
            backend=args.backend,
            output_root=args.output,
            sample_size=args.sample_size,
            seed=args.seed,
            nlist=args.nlist,
            m=args.m,
            nbits=args.nbits,
            opq_dim=args.opq_dim,
            nprobe=args.nprobe,
            training_sample_size=args.training_sample_size,
        )
        bundle = build_phase2a_index_bundle(engine, spec)
        print(json.dumps(bundle.summary(), indent=2))
    elif args.command == 'index-suite':
        specs = [
            Phase2AIndexSpec(
                index_family=family,
                backend=args.backend,
                output_root=args.output,
                sample_size=args.sample_size,
                seed=args.seed,
                nlist=args.nlist,
                m=args.m,
                nbits=args.nbits,
                opq_dim=args.opq_dim,
                nprobe=args.nprobe,
                training_sample_size=args.training_sample_size,
            )
            for family in args.families
        ]
        bundles = build_phase2a_index_suite(engine, specs)
        print(json.dumps([bundle.summary() for bundle in bundles], indent=2))
