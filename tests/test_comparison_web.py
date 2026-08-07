from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from multimodal_rag_failure_atlas.comparison_web import create_comparison_app


class FakeComparisonSearch:
    def __init__(self, image_path: Path) -> None:
        self.indexed_images = 5000
        self.model_name = 'test/clip'
        self.index_families = ['flat', 'pq']
        self.image_by_name = {'sample.jpg': image_path}

    def configuration(self):
        return [
            {
                'index_family': family,
                'backend': 'cpu',
                'index_size_mib': 10.0 if family == 'flat' else 0.25,
                'bytes_per_vector': 2048 if family == 'flat' else 50,
                'compression_ratio_vs_flat': 1.0 if family == 'flat' else 40.0,
                'build_time_seconds': 0.1,
            }
            for family in self.index_families
        ]

    def search(self, caption: str, *, top_k: int = 5):
        result = {
            'rank': 1,
            'image_id': 1,
            'file_name': 'sample.jpg',
            'path': str(self.image_by_name['sample.jpg']),
            'score': 0.75,
            'captions': ['A dog in grass.'],
        }
        return [
            {
                'index_family': family,
                'latency_ms': 1.5,
                'index': self.configuration()[position],
                'results': [dict(result)],
            }
            for position, family in enumerate(self.index_families)
        ]


class FakeJudge:
    model = 'test/judge'

    async def judge_async(self, query: str, results):
        return [
            {
                **results[0],
                'semantic_grade': 2,
                'semantic_label': 'highly relevant',
                'semantic_reason': 'The image matches the caption.',
            }
        ]


def test_comparison_api_retrieves_then_judges_shared_results_once(tmp_path) -> None:
    image_path = tmp_path / 'sample.jpg'
    Image.new('RGB', (4, 4)).save(image_path)
    report_path = tmp_path / 'report.html'
    report_path.write_text('<html>Q100</html>', encoding='utf-8')
    client = TestClient(
        create_comparison_app(
            FakeComparisonSearch(image_path),
            semantic_judge=FakeJudge(),
            evaluation_report_path=report_path,
        )
    )

    config = client.get('/api/comparison/config').json()
    assert config['indexed_images'] == 5000
    assert config['indexes'][1]['compression_ratio_vs_flat'] == 40.0

    search = client.get(
        '/api/comparison/search', params={'caption': 'a dog', 'top_k': 1}
    ).json()
    assert len(search['runs']) == 2
    assert search['runs'][0]['semantic_summary'] is None
    assert search['runs'][0]['results'][0]['semantic_grade'] is None

    judged = client.get(
        '/api/comparison/judge', params={'caption': 'a dog', 'top_k': 1}
    ).json()
    for run in judged['runs']:
        assert run['semantic_summary']['precision_at_k'] == 1.0
        assert run['semantic_summary']['ndcg_at_k'] == 1.0
        assert run['results'][0]['semantic_grade'] == 2

    assert client.get('/comparison/images/sample.jpg').status_code == 200
    assert client.get('/comparison/evaluation-report').status_code == 200
    assert client.get('/').status_code == 200
    assert 'One caption. Five indexes.' in client.get('/').text
