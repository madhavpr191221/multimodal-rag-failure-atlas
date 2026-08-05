from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class HardQuery:
    id: str
    category: str
    difficulty: str
    query: str
    expected_failure: str
    source: str | None = None
    notes: str | None = None
    gold_image_ids: list[int] | None = None


def _validate_query_payload(payload: Any) -> list[dict[str, Any]]:
    if not isinstance(payload, dict):
        raise ValueError('queries.json must contain a top-level object')
    queries = payload.get('queries')
    if not isinstance(queries, list) or not queries:
        raise ValueError('queries.json must contain a non-empty queries list')
    return queries


def _parse_json_query(entry: dict[str, Any]) -> HardQuery:
    query_id = str(entry.get('id', '')).strip()
    if not query_id:
        raise ValueError(f'invalid query entry without id: {entry!r}')

    query_text = str(entry.get('query', '')).strip()
    category = str(entry.get('category', '')).strip()
    difficulty = str(entry.get('difficulty', '')).strip()
    expected_failure = str(entry.get('expected_failure', '')).strip()
    if not all((query_text, category, difficulty, expected_failure)):
        raise ValueError(f'invalid query entry with missing required fields: {entry!r}')

    gold_image_ids = entry.get('gold_image_ids')
    parsed_gold_image_ids: list[int] | None = None
    if gold_image_ids is not None:
        if not isinstance(gold_image_ids, list):
            raise ValueError(f'gold_image_ids must be a list when present: {entry!r}')
        parsed_gold_image_ids = [int(image_id) for image_id in gold_image_ids]

    source = entry.get('source')
    notes = entry.get('notes')
    return HardQuery(
        id=query_id,
        category=category,
        difficulty=difficulty,
        query=query_text,
        expected_failure=expected_failure,
        source=str(source).strip() if source is not None else None,
        notes=str(notes).strip() if notes is not None else None,
        gold_image_ids=parsed_gold_image_ids,
    )


def load_hard_queries(path: str | Path | None = None) -> list[HardQuery]:
    if path is None:
        path = Path('data/benchmarks/queries.json')
    path = Path(path)
    if path.suffix.lower() != '.json':
        raise ValueError('hard query source must be a JSON file')
    payload = json.loads(path.read_text(encoding='utf-8'))
    entries = _validate_query_payload(payload)
    return [_parse_json_query(entry) for entry in entries]
