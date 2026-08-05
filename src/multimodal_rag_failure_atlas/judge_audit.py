from __future__ import annotations

import csv
import json
import shutil
from dataclasses import dataclass
from html import escape
from pathlib import Path

from multimodal_rag_failure_atlas.judge import SemanticJudge


@dataclass(frozen=True, slots=True)
class JudgeAuditRun:
    output_directory: Path
    audit_path: Path
    csv_path: Path
    summary_path: Path
    report_path: Path
    summary: dict[str, object]


def _pair_from_result(run: dict[str, object], result: dict[str, object]) -> dict[str, object]:
    query = run['query']
    return {
        'audit_id': f"{query['id']}--{int(result['image_id'])}",
        'query_id': str(query['id']),
        'query': str(query['query']),
        'category': str(query['category']),
        'difficulty': str(query['difficulty']),
        'source_index': str(run['index_family']),
        'original_rank': int(result['rank']),
        'image_id': int(result['image_id']),
        'file_name': str(result['file_name']),
        'path': str(result['path']),
        'captions': [str(caption) for caption in result.get('captions', [])],
        'original_grade': (
            int(result['semantic_grade'])
            if result.get('semantic_grade') is not None
            else None
        ),
        'original_label': result.get('semantic_label'),
        'original_reason': result.get('semantic_reason'),
        'audit_grade': None,
        'audit_label': None,
        'audit_reason': None,
        'audit_error': None,
        'grade_changed': None,
        'human_grade': None,
        'human_alignment_ok': None,
        'human_notes': None,
    }


def select_audit_pairs(
    runs: list[dict[str, object]],
    *,
    limit: int = 25,
) -> list[dict[str, object]]:
    if limit <= 0:
        raise ValueError('limit must be positive')

    selected: list[dict[str, object]] = []
    selected_keys: set[tuple[str, int]] = set()

    def add(run: dict[str, object], result: dict[str, object]) -> None:
        key = (str(run['query']['id']), int(result['image_id']))
        if key in selected_keys or len(selected) >= limit:
            return
        selected.append(_pair_from_result(run, result))
        selected_keys.add(key)

    for run in runs:
        if run['index_family'] == 'flat' and run['results']:
            add(run, run['results'][0])

    approximate_runs = [run for run in runs if run['index_family'] != 'flat']
    for target_grade in (0, 1, 2):
        for run in approximate_runs:
            for result in run['results']:
                if result.get('semantic_grade') == target_grade:
                    add(run, result)
                    break
            if len(selected) >= limit:
                return selected

    for run in approximate_runs:
        for result in run['results']:
            add(run, result)
            if len(selected) >= limit:
                return selected
    return selected


def _audit_pair(
    pair: dict[str, object],
    semantic_judge: SemanticJudge,
) -> dict[str, object]:
    candidate = {
        'rank': 1,
        'image_id': pair['image_id'],
        'file_name': pair['file_name'],
        'path': pair['path'],
        'captions': pair['captions'],
        'score': 0.0,
    }
    audited = dict(pair)
    try:
        judgment = semantic_judge.judge(str(pair['query']), [candidate])[0]
    except Exception as error:  # pragma: no cover - external API
        audited['audit_error'] = str(error)
        return audited

    audited['audit_grade'] = judgment.get('semantic_grade')
    audited['audit_label'] = judgment.get('semantic_label')
    audited['audit_reason'] = judgment.get('semantic_reason')
    audited['grade_changed'] = audited['original_grade'] != audited['audit_grade']
    return audited


def _build_summary(records: list[dict[str, object]]) -> dict[str, object]:
    completed = [record for record in records if record['audit_grade'] is not None]
    agreements = [
        record
        for record in completed
        if record['original_grade'] == record['audit_grade']
    ]
    transitions: dict[str, int] = {}
    for record in completed:
        transition = f"{record['original_grade']}->{record['audit_grade']}"
        transitions[transition] = transitions.get(transition, 0) + 1
    return {
        'selected_pairs': len(records),
        'completed_audits': len(completed),
        'audit_errors': sum(record['audit_error'] is not None for record in records),
        'grade_agreements': len(agreements),
        'grade_changes': len(completed) - len(agreements),
        'grade_agreement_rate': len(agreements) / len(completed) if completed else None,
        'grade_transitions': dict(sorted(transitions.items())),
        'manual_reviews_completed': sum(
            record['human_alignment_ok'] is not None for record in records
        ),
    }


def _write_csv(path: Path, records: list[dict[str, object]]) -> None:
    fieldnames = [
        'audit_id',
        'query_id',
        'query',
        'category',
        'difficulty',
        'source_index',
        'original_rank',
        'image_id',
        'file_name',
        'original_grade',
        'original_label',
        'original_reason',
        'audit_grade',
        'audit_label',
        'audit_reason',
        'audit_error',
        'grade_changed',
        'human_grade',
        'human_alignment_ok',
        'human_notes',
    ]
    with path.open('w', encoding='utf-8', newline='') as file_handle:
        writer = csv.DictWriter(file_handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(
            {field: record.get(field) for field in fieldnames}
            for record in records
        )


def _copy_images(output_directory: Path, records: list[dict[str, object]]) -> None:
    image_directory = output_directory / 'images'
    image_directory.mkdir(parents=True, exist_ok=True)
    for record in records:
        source = Path(str(record['path']))
        destination = image_directory / str(record['file_name'])
        if not destination.exists():
            shutil.copy2(source, destination)


def _grade_text(grade: object, label: object) -> str:
    if grade is None:
        return 'Not available'
    return f'{int(grade)} · {label}'


def _render_report(
    records: list[dict[str, object]],
    summary: dict[str, object],
) -> str:
    cards = []
    for record in records:
        changed_class = 'changed' if record['grade_changed'] else 'same'
        cards.append(
            f"""
            <article class="audit-card {changed_class}">
              <header>
                <span>{escape(str(record['source_index']))} · rank {record['original_rank']}</span>
                <strong>{escape(str(record['audit_id']))}</strong>
              </header>
              <h2>{escape(str(record['query']))}</h2>
              <img src="images/{escape(str(record['file_name']))}" alt="">
              <div class="judgments">
                <section>
                  <p>Original batched judgment</p>
                  <strong>{escape(_grade_text(record['original_grade'], record['original_label']))}</strong>
                  <span>{escape(str(record['original_reason'] or ''))}</span>
                </section>
                <section>
                  <p>Single-image audit</p>
                  <strong>{escape(_grade_text(record['audit_grade'], record['audit_label']))}</strong>
                  <span>{escape(str(record['audit_reason'] or record['audit_error'] or ''))}</span>
                </section>
              </div>
              <footer>
                <span>{escape(str(record['file_name']))}</span>
                <b>{'Grade changed' if record['grade_changed'] else 'Same grade'}</b>
              </footer>
            </article>
            """
        )

    agreement = summary['grade_agreement_rate']
    agreement_text = '—' if agreement is None else f'{float(agreement) * 100:.1f}%'
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Semantic judge audit</title>
  <style>
    :root {{ --paper:#f5f2eb; --card:#fff; --ink:#17201f; --muted:#65716d; --line:#ddd8cf; --accent:#c84f31; --ok:#24745a; }}
    * {{ box-sizing:border-box; }}
    body {{ margin:0; background:var(--paper); color:var(--ink); font-family:system-ui,sans-serif; }}
    main {{ width:min(1200px,calc(100% - 32px)); margin:auto; padding:36px 0 72px; }}
    .intro {{ max-width:850px; }}
    .intro p {{ color:var(--muted); line-height:1.5; }}
    .summary {{ display:flex; gap:12px; flex-wrap:wrap; margin:24px 0; }}
    .metric {{ background:var(--card); border:1px solid var(--line); border-radius:14px; padding:14px 18px; }}
    .metric span {{ display:block; color:var(--muted); font-size:.75rem; text-transform:uppercase; }}
    .metric strong {{ display:block; font-size:1.5rem; margin-top:5px; }}
    .audit-card {{ background:var(--card); border:1px solid var(--line); border-left:5px solid var(--ok); border-radius:18px; padding:18px; margin:18px 0; }}
    .audit-card.changed {{ border-left-color:var(--accent); }}
    .audit-card header,.audit-card footer {{ display:flex; justify-content:space-between; gap:12px; color:var(--muted); font-size:.8rem; }}
    .audit-card h2 {{ font-size:1.25rem; margin:14px 0; }}
    .audit-card img {{ width:100%; max-height:520px; object-fit:contain; background:#eee; border-radius:12px; }}
    .judgments {{ display:grid; grid-template-columns:1fr 1fr; gap:12px; margin:14px 0; }}
    .judgments section {{ border:1px solid var(--line); border-radius:12px; padding:14px; }}
    .judgments p {{ color:var(--muted); margin:0 0 8px; }}
    .judgments span {{ display:block; color:var(--muted); line-height:1.45; margin-top:8px; }}
    @media(max-width:700px) {{ .judgments {{ grid-template-columns:1fr; }} }}
  </style>
</head>
<body>
<main>
  <section class="intro">
    <p>Phase 3 · judge validation gate</p>
    <h1>Single-image semantic judge audit</h1>
    <p>Each image below was judged again in isolation. Grade agreement is useful, but visible image–reason alignment still requires manual review.</p>
  </section>
  <section class="summary">
    <div class="metric"><span>Pairs</span><strong>{summary['selected_pairs']}</strong></div>
    <div class="metric"><span>Agreement</span><strong>{agreement_text}</strong></div>
    <div class="metric"><span>Grade changes</span><strong>{summary['grade_changes']}</strong></div>
    <div class="metric"><span>Errors</span><strong>{summary['audit_errors']}</strong></div>
  </section>
  {''.join(cards)}
</main>
</body>
</html>
"""


def run_judge_audit(
    *,
    benchmark_path: str | Path = Path('outputs/phase2/index-comparison/results.json'),
    output_directory: str | Path = Path('outputs/phase3/judge-audit'),
    semantic_judge: SemanticJudge,
    limit: int = 25,
) -> JudgeAuditRun:
    benchmark_path = Path(benchmark_path)
    payload = json.loads(benchmark_path.read_text(encoding='utf-8'))
    selected_records = select_audit_pairs(payload['runs'], limit=limit)

    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    audit_path = output_directory / 'audit.json'
    csv_path = output_directory / 'audit.csv'
    summary_path = output_directory / 'summary.json'
    report_path = output_directory / 'report.html'

    existing_records: dict[str, dict[str, object]] = {}
    if audit_path.exists():
        existing_payload = json.loads(audit_path.read_text(encoding='utf-8'))
        existing_records = {
            str(record['audit_id']): record
            for record in existing_payload.get('records', [])
        }

    audited_records = [
        existing_records.get(str(record['audit_id']), record)
        for record in selected_records
    ]
    for index, record in enumerate(audited_records, start=1):
        if record.get('audit_grade') is not None:
            continue
        print(
            f"Auditing pair {index}/{len(audited_records)}: "
            f"{record['query_id']} / {record['file_name']}",
            flush=True,
        )
        retry_record = {
            **record,
            'audit_error': None,
            'grade_changed': None,
        }
        audited_records[index - 1] = _audit_pair(retry_record, semantic_judge)

    summary = _build_summary(audited_records)
    audit_path.write_text(
        json.dumps({'summary': summary, 'records': audited_records}, indent=2),
        encoding='utf-8',
    )
    summary_path.write_text(json.dumps(summary, indent=2), encoding='utf-8')
    _write_csv(csv_path, audited_records)
    _copy_images(output_directory, audited_records)
    report_path.write_text(
        _render_report(audited_records, summary),
        encoding='utf-8',
    )
    return JudgeAuditRun(
        output_directory=output_directory,
        audit_path=audit_path,
        csv_path=csv_path,
        summary_path=summary_path,
        report_path=report_path,
        summary=summary,
    )
