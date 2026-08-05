from __future__ import annotations

import json
import time
from dataclasses import dataclass
from html import escape
from pathlib import Path

from multimodal_rag_failure_atlas.experiment import ImageSearch
from multimodal_rag_failure_atlas.index_benchmark import (
    DEFAULT_FROZEN_INDEX_CONFIG,
    load_frozen_index_config,
)
from multimodal_rag_failure_atlas.indexing.faiss_bundles import (
    Phase2AIndexSpec,
    build_phase2a_index_suite,
)


@dataclass(frozen=True, slots=True)
class IndexBuildRun:
    output_directory: Path
    summary_path: Path
    report_path: Path
    summary: dict[str, object]


def _validate_engine(engine: ImageSearch, config: dict[str, object]) -> None:
    dataset = config['dataset']
    embedding = config['embedding']
    expected_count = int(dataset['indexed_vectors'])
    if len(engine.images) != expected_count:
        raise ValueError(
            f'frozen config requires {expected_count} indexed vectors; '
            f'engine contains {len(engine.images)}'
        )
    if int(dataset['training_vectors']) != expected_count:
        raise ValueError('training and indexed vector counts must match for v1')
    if engine.model_name != embedding['model']:
        raise ValueError('embedding model does not match frozen index config')
    if int(engine.image_vectors.shape[1]) != int(embedding['dimension']):
        raise ValueError('embedding dimension does not match frozen index config')
    if engine.seed != int(config['seed']):
        raise ValueError('sampling seed does not match frozen index config')


def _build_specs(
    engine: ImageSearch,
    config: dict[str, object],
    output_directory: Path,
) -> list[Phase2AIndexSpec]:
    ivf = config['ivf']
    pq = config['pq']
    opq = config['opq']
    return [
        Phase2AIndexSpec(
            index_family=family,
            backend=str(config['backend_preference']),
            output_root=output_directory / 'indexes',
            sample_size=len(engine.images),
            seed=engine.seed,
            nlist=int(ivf['nlist']),
            nprobe=int(ivf['nprobe']),
            m=int(pq['m']),
            nbits=int(pq['nbits']),
            opq_dim=int(opq['output_dimension']),
            training_sample_size=len(engine.images),
        )
        for family in config['index_families']
    ]


def _render_report(summary: dict[str, object]) -> str:
    rows = []
    for index in summary['indexes']:
        rows.append(
            f"""
            <tr>
              <th>{escape(str(index['index_family']))}</th>
              <td>{escape(str(index['backend']))}</td>
              <td>{float(index['training_time_seconds']):.4f}</td>
              <td>{float(index['add_time_seconds']):.4f}</td>
              <td>{float(index['serialization_time_seconds']):.4f}</td>
              <td>{float(index['concurrent_build_time_seconds']):.4f}</td>
              <td>{float(index['add_vectors_per_second']):,.1f}</td>
              <td>{float(index['index_size_mib']):.3f}</td>
              <td>{float(index['bytes_per_vector']):.2f}</td>
              <td>{float(index['compression_ratio_vs_flat']):.2f}x</td>
            </tr>
            """
        )
    config = summary['configuration']
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>FAISS index construction benchmark</title>
  <style>
    :root {{ --paper:#f5f2eb; --card:#fff; --ink:#17201f; --muted:#65716d; --line:#ddd8cf; }}
    * {{ box-sizing:border-box; }}
    body {{ margin:0; background:var(--paper); color:var(--ink); font-family:system-ui,sans-serif; }}
    main {{ width:min(1500px,calc(100% - 32px)); margin:auto; padding:36px 0 72px; }}
    .intro {{ max-width:900px; }}
    .intro p {{ color:var(--muted); line-height:1.5; }}
    .facts {{ display:flex; flex-wrap:wrap; gap:12px; margin:24px 0; }}
    .fact {{ background:var(--card); border:1px solid var(--line); border-radius:14px; padding:14px 18px; }}
    .fact strong {{ display:block; font-size:1.3rem; }}
    .fact span {{ color:var(--muted); font-size:.78rem; text-transform:uppercase; }}
    .table-wrap {{ overflow:auto; background:var(--card); border:1px solid var(--line); border-radius:18px; }}
    table {{ width:100%; min-width:1250px; border-collapse:collapse; }}
    th,td {{ padding:14px; text-align:right; border-bottom:1px solid var(--line); }}
    th:first-child {{ text-align:left; }}
    thead th {{ color:var(--muted); font-size:.75rem; text-transform:uppercase; letter-spacing:.05em; }}
  </style>
</head>
<body>
<main>
  <section class="intro">
    <p>Phase 2 · frozen index generation</p>
    <h1>FAISS index construction benchmark</h1>
    <p>All index families use the same 5,000 normalized CLIP embeddings. Builds run concurrently on CPU; per-index times therefore include resource contention.</p>
  </section>
  <section class="facts">
    <div class="fact"><strong>{int(config['indexed_vectors']):,}</strong><span>Indexed vectors</span></div>
    <div class="fact"><strong>{int(config['training_vectors']):,}</strong><span>Training vectors</span></div>
    <div class="fact"><strong>{int(config['parallel_workers'])}</strong><span>Requested workers</span></div>
    <div class="fact"><strong>{float(summary['suite_wall_time_seconds']):.3f}s</strong><span>Suite wall time</span></div>
  </section>
  <div class="table-wrap">
    <table>
      <thead><tr><th>Index type</th><th>Backend</th><th>Training time (s)</th><th>Add 5,000 vectors (s)</th><th>Serialization time (s)</th><th>Concurrent build time (s)</th><th>Add throughput (vectors/s)</th><th>Index storage (MiB)</th><th>Bytes/vector</th><th>Compression vs Flat</th></tr></thead>
      <tbody>{''.join(rows)}</tbody>
    </table>
  </div>
</main>
</body>
</html>
"""


def run_frozen_index_build(
    engine: ImageSearch,
    *,
    config_path: str | Path = DEFAULT_FROZEN_INDEX_CONFIG,
    output_directory: str | Path = Path('outputs/phase2/index-build-v1'),
    parallel_workers: int = 5,
) -> IndexBuildRun:
    if parallel_workers <= 0:
        raise ValueError('parallel_workers must be positive')
    config = load_frozen_index_config(config_path)
    _validate_engine(engine, config)
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    specs = _build_specs(engine, config, output_directory)

    suite_start = time.perf_counter()
    build_results = build_phase2a_index_suite(
        engine,
        specs,
        max_workers=parallel_workers,
    )
    suite_wall_time_seconds = time.perf_counter() - suite_start
    flat_size_bytes = next(
        result.index_size_bytes
        for result in build_results
        if result.spec.index_family == 'flat'
    )

    indexes = []
    for result in build_results:
        metrics = result.metrics
        add_time = float(metrics['add_time_seconds'])
        indexes.append(
            {
                'index_family': result.spec.index_family,
                'backend': result.backend,
                'training_time_seconds': float(metrics['training_time_seconds']),
                'add_time_seconds': add_time,
                'serialization_time_seconds': float(metrics['serialization_time_seconds']),
                'concurrent_build_time_seconds': float(metrics['total_build_time_seconds']),
                'add_vectors_per_second': len(engine.images) / add_time if add_time else None,
                'index_size_bytes': result.index_size_bytes,
                'index_size_mib': result.index_size_bytes / 1024 / 1024,
                'bytes_per_vector': result.index_size_bytes / len(engine.images),
                'compression_ratio_vs_flat': flat_size_bytes / result.index_size_bytes,
                'bundle_directory': str(result.bundle_dir),
            }
        )

    summary = {
        'configuration': {
            'config_id': config['config_id'],
            'config_sha256': config['sha256'],
            'config_path': config['path'],
            'training_vectors': config['dataset']['training_vectors'],
            'indexed_vectors': config['dataset']['indexed_vectors'],
            'parallel_workers': parallel_workers,
            'embedding_model': config['embedding']['model'],
            'embedding_dimension': config['embedding']['dimension'],
        },
        'suite_wall_time_seconds': suite_wall_time_seconds,
        'indexes': indexes,
    }
    summary_path = output_directory / 'build-summary.json'
    report_path = output_directory / 'build-report.html'
    summary_path.write_text(json.dumps(summary, indent=2), encoding='utf-8')
    report_path.write_text(_render_report(summary), encoding='utf-8')
    return IndexBuildRun(
        output_directory=output_directory,
        summary_path=summary_path,
        report_path=report_path,
        summary=summary,
    )