from __future__ import annotations

from dataclasses import dataclass
from importlib import resources
from pathlib import Path


@dataclass(frozen=True, slots=True)
class HardQuery:
    category: str
    difficulty: str
    query: str
    expected_failure: str


def _parse_hard_query_line(line: str) -> HardQuery:
    parts = [part.strip() for part in line.split('|')]
    if len(parts) != 4:
        raise ValueError(f'invalid hard query line: {line!r}')
    return HardQuery(
        category=parts[0],
        difficulty=parts[1],
        query=parts[2],
        expected_failure=parts[3],
    )


def load_hard_queries(path: str | Path | None = None) -> list[HardQuery]:
    if path is None:
        package_file = resources.files(__package__).joinpath('hard_queries.txt')
        raw_text = package_file.read_text(encoding='utf-8')
    else:
        raw_text = Path(path).read_text(encoding='utf-8')

    queries: list[HardQuery] = []
    for raw_line in raw_text.splitlines():
        line = raw_line.strip().lstrip('\ufeff')
        if not line or line.startswith('#'):
            continue
        queries.append(_parse_hard_query_line(line))
    return queries
