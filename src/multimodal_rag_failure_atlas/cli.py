from __future__ import annotations

import argparse
import json
from pathlib import Path

from multimodal_rag_failure_atlas.experiment import (
    DEFAULT_ANNOTATIONS,
    DEFAULT_IMAGES,
    DEFAULT_MODEL,
    ImageSearch,
)


def _add_common_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument('--annotations', type=Path, default=DEFAULT_ANNOTATIONS)
    parser.add_argument('--images', type=Path, default=DEFAULT_IMAGES)
    parser.add_argument('--sample-size', type=int, default=100)
    parser.add_argument('--seed', type=int, default=17)
    parser.add_argument('--model', default=DEFAULT_MODEL)
    parser.add_argument('--device', default='auto')


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog='mmra')
    commands = parser.add_subparsers(dest='command', required=True)

    search_parser = commands.add_parser('search')
    search_parser.add_argument('caption')
    search_parser.add_argument('--top-k', type=int, default=5)
    _add_common_arguments(search_parser)

    evaluate_parser = commands.add_parser('evaluate')
    evaluate_parser.add_argument('--output', type=Path, default=Path('outputs'))
    _add_common_arguments(evaluate_parser)

    web_parser = commands.add_parser('web')
    web_parser.add_argument('--top-k', type=int, default=5)
    web_parser.add_argument('--host', default='127.0.0.1')
    web_parser.add_argument('--port', type=int, default=7860)
    _add_common_arguments(web_parser)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    engine = ImageSearch(
        annotations_path=args.annotations,
        images_directory=args.images,
        sample_size=args.sample_size,
        seed=args.seed,
        model_name=args.model,
        device=args.device,
    )

    if args.command == 'search':
        for rank, result in enumerate(
            engine.search(args.caption, top_k=args.top_k),
            start=1,
        ):
            file_name = result['file_name']
            score = float(result['score'])
            print(f'{rank}. {file_name} score={score:.4f}')
    elif args.command == 'evaluate':
        metrics = engine.evaluate(args.output)
        print(json.dumps(metrics, indent=2))
        print(f'Outputs: {args.output}')
    elif args.command == 'web':
        from multimodal_rag_failure_atlas.web import launch_web

        launch_web(
            engine,
            default_top_k=args.top_k,
            host=args.host,
            port=args.port,
        )
