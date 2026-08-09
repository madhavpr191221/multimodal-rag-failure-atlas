from __future__ import annotations

import html
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Callable

from multimodal_rag_failure_atlas.judge import GenerationFailureAudit


def _is_failure(record: dict[str, object]) -> bool:
    judgment = record.get('judgment') or {}
    return bool(
        record.get('error')
        or int(judgment.get('query_fidelity', 5)) <= 3
        or int(judgment.get('attribute_relation_fidelity', 5)) <= 3
        or judgment.get('contradictions')
    )


def _failure_sort_key(record: dict[str, object]) -> tuple[int, int, int, str]:
    judgment = record.get('judgment') or {}
    return (
        int(judgment.get('query_fidelity', 0)),
        int(judgment.get('attribute_relation_fidelity', 0)),
        -len(judgment.get('contradictions') or []),
        str(record.get('query_id', '')),
    )


def select_failure_cases(
    records: list[dict[str, object]],
    *,
    cases_per_index: int = 3,
) -> list[dict[str, object]]:
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for record in records:
        if _is_failure(record):
            grouped[str(record['index_family'])].append(record)
    selected: list[dict[str, object]] = []
    for index_family in sorted(grouped):
        selected.extend(sorted(grouped[index_family], key=_failure_sort_key)[:cases_per_index])
    return selected


def _image_path(record: dict[str, object]) -> Path:
    return Path(str(record['image_path'])).resolve()


def _relative_image_path(record: dict[str, object], output_directory: Path) -> str:
    try:
        return _image_path(record).relative_to(output_directory).as_posix()
    except ValueError:
        return _image_path(record).as_posix()


def render_failure_report(
    *,
    records: list[dict[str, object]],
    audits: list[dict[str, object]],
    output_directory: Path,
) -> str:
    audits_by_key = {
        (str(audit['query_id']), str(audit['index_family'])): audit
        for audit in audits
    }
    category_counts: dict[str, Counter[str]] = defaultdict(Counter)
    for audit in audits:
        category_counts[str(audit['index_family'])][str(audit['audit']['failure_category'])] += 1
    summary_rows = []
    for index_family in sorted({str(record['index_family']) for record in records}):
        failures = [record for record in records if str(record['index_family']) == index_family and _is_failure(record)]
        categories = category_counts[index_family]
        category_text = ', '.join(
            f'{html.escape(category)} ({count})'
            for category, count in sorted(categories.items())
        ) or 'No audited cases'
        summary_rows.append(
            f'<tr><td>{html.escape(index_family)}</td>'
            f'<td>{len(failures)}</td><td>{category_text}</td></tr>'
        )

    cards = []
    for record in records:
        key = (str(record['query_id']), str(record['index_family']))
        audit = audits_by_key.get(key)
        if audit is None:
            continue
        judgment = record.get('judgment') or {}
        captions = ''.join(
            f'<li>{html.escape(str(item.get("text", "")))}</li>'
            for item in record.get('retrieved_captions', [])
        )
        audit_data = audit['audit']
        cards.append(
            '<article class="case">'
            f'<header><span>{html.escape(str(record["index_family"]))}</span>'
            f'<strong>{html.escape(str(record["query"]))}</strong></header>'
            f'<img src="{html.escape(_relative_image_path(record, output_directory))}" alt="generated image">'
            f'<p><b>Scores:</b> query {judgment.get("query_fidelity", "-")}/5, '
            f'attributes {judgment.get("attribute_relation_fidelity", "-")}/5, '
            f'coherence {judgment.get("visual_coherence", "-")}/5</p>'
            f'<p><b>Category:</b> {html.escape(str(audit_data["failure_category"]))} · '
            f'<b>Severity:</b> {html.escape(str(audit_data["severity"]))} · '
            f'<b>Confidence:</b> {html.escape(str(audit_data["confidence"]))}</p>'
            f'<p>{html.escape(str(audit_data["reason"]))}</p>'
            f'<p><b>Retrieved-caption evidence:</b> {html.escape(str(audit_data["retrieval_evidence"]))}</p>'
            f'<p><b>Generated-image evidence:</b> {html.escape(str(audit_data["generation_evidence"]))}</p>'
            f'<details><summary>Retrieved captions ({len(record.get("retrieved_captions", []))})</summary><ol>{captions}</ol></details>'
            '</article>'
        )
    return (
        '<!doctype html><html><head><meta charset="utf-8">'
        '<title>Generation failure analysis</title><style>'
        'body{font-family:Arial,sans-serif;max-width:1500px;margin:2rem auto;padding:0 1rem;color:#10211f}'
        'table{width:100%;border-collapse:collapse;margin:1rem 0 2rem}th,td{padding:.7rem;border:1px solid #ddd;text-align:left}'
        '.cases{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:1rem}'
        '.case{border:1px solid #ddd;border-radius:12px;padding:1rem}.case header{display:grid;gap:.5rem}'
        '.case header span{color:#e55d34;font-weight:bold;text-transform:uppercase}.case img{width:100%;aspect-ratio:1;object-fit:cover;margin:1rem 0}'
        '.case p{line-height:1.45}.case ol{padding-left:1.4rem}@media(max-width:900px){.cases{grid-template-columns:1fr 1fr}}@media(max-width:600px){.cases{grid-template-columns:1fr}}'
        '</style></head><body><h1>Generation failure analysis</h1>'
        '<p>Cases are selected from the existing Q10 generation run. The second VLM pass labels visible failure patterns; it does not mechanically attribute failures to an index.</p>'
        '<h2>Failure summary</h2><table><thead><tr><th>Index</th><th>Failed cases</th><th>Audited categories</th></tr></thead><tbody>'
        f'{"".join(summary_rows)}</tbody></table><h2>Audited cases</h2><main class="cases">'
        f'{"".join(cards)}</main></body></html>'
    )


def analyze_generation_failures(
    *,
    results_path: str | Path,
    output_directory: str | Path,
    judge: object,
    cases_per_index: int = 3,
) -> dict[str, object]:
    results_path = Path(results_path)
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    records = json.loads(results_path.read_text(encoding='utf-8'))
    selected = select_failure_cases(records, cases_per_index=cases_per_index)
    audits: list[dict[str, object]] = []
    for position, record in enumerate(selected, start=1):
        image_path = _image_path(record)
        print(
            f'Auditing failure {position}/{len(selected)}: '
            f'{record["index_family"]} / {record["query_id"]}',
            flush=True,
        )
        if not image_path.exists():
            print(f'  skipped missing image: {image_path}', flush=True)
            continue
        audit_method: Callable[..., object] = getattr(judge, 'audit_generated_failure')
        audit = GenerationFailureAudit.model_validate(
            audit_method(
                str(record['query']),
                [str(item.get('text', '')) for item in record.get('retrieved_captions', [])],
                image_path,
                record.get('judgment') or {},
            )
        ).model_dump()
        audits.append(
            {
                'query_id': record['query_id'],
                'index_family': record['index_family'],
                'audit': audit,
            }
        )
    output = {
        'results_path': str(results_path),
        'record_count': len(records),
        'failure_count': sum(_is_failure(record) for record in records),
        'selected_case_count': len(selected),
        'audited_case_count': len(audits),
        'audits': audits,
    }
    json_path = output_directory / 'generation-failure-analysis.json'
    json_path.write_text(json.dumps(output, indent=2), encoding='utf-8')
    report_path = output_directory / 'generation-failure-report.html'
    report_path.write_text(
        render_failure_report(
            records=records,
            audits=audits,
            output_directory=results_path.parent,
        ),
        encoding='utf-8',
    )
    return {
        **output,
        'json_path': str(json_path),
        'report_path': str(report_path),
    }
