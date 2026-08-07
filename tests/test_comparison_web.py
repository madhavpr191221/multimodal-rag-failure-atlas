from __future__ import annotations

import io
import json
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

    def search_image(self, image_bytes: bytes, *, top_k: int = 5):
        return self.search('image query', top_k=top_k)


class FakeJudge:
    model = 'test/judge'
    image_calls = 0

    async def judge_async(self, query: str, results):
        return [
            {
                **results[0],
                'semantic_grade': 2,
                'semantic_label': 'highly relevant',
                'semantic_reason': 'The image matches the caption.',
            }
        ]

    async def judge_image_async(self, query_image: bytes, results, *, query_mime_type: str):
        self.image_calls += 1
        assert query_image.startswith(b'\x89PNG')
        assert query_mime_type == 'image/png'
        return [
            {
                **results[0],
                'semantic_grade': 2,
                'semantic_label': 'highly relevant',
                'semantic_reason': 'The images depict similar content.',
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
    assert 'Measure retrieval quality, index by index.' in client.get('/').text


def test_image_query_retrieves_judges_and_reuses_duplicate_candidates(tmp_path) -> None:
    image_path = tmp_path / 'sample.jpg'
    Image.new('RGB', (4, 4)).save(image_path)
    judge = FakeJudge()
    client = TestClient(
        create_comparison_app(
            FakeComparisonSearch(image_path),
            semantic_judge=judge,
        )
    )
    query = io.BytesIO()
    Image.new('RGB', (4, 4), color='red').save(query, format='PNG')
    image_bytes = query.getvalue()
    upload = {'image': ('query.png', image_bytes, 'image/png')}

    search_response = client.post(
        '/api/comparison/image-search', files=upload, params={'top_k': 1}
    )
    assert search_response.status_code == 200
    assert search_response.json()['query_type'] == 'image'
    assert search_response.json()['runs'][0]['results'][0]['semantic_grade'] is None

    judged_response = client.post(
        '/api/comparison/image-judge',
        files={'image': ('query.png', image_bytes, 'image/png')},
        params={'top_k': 1},
    )
    assert judged_response.status_code == 200
    assert judge.image_calls == 1
    for run in judged_response.json()['runs']:
        assert run['semantic_summary']['precision_at_k'] == 1.0
        assert run['results'][0]['semantic_grade'] == 2

    invalid_response = client.post(
        '/api/comparison/image-search',
        files={'image': ('query.txt', b'not an image', 'text/plain')},
    )
    assert invalid_response.status_code == 415


def test_failure_atlas_loads_filters_and_serves_saved_images(tmp_path) -> None:
    image_path = tmp_path / 'sample.jpg'
    Image.new('RGB', (4, 4)).save(image_path)
    atlas_path = tmp_path / 'failure-atlas'
    images_path = atlas_path / 'images'
    images_path.mkdir(parents=True)
    Image.new('RGB', (4, 4), color='blue').save(images_path / 'flat.jpg')
    Image.new('RGB', (4, 4), color='red').save(images_path / 'approx.jpg')
    (atlas_path / 'report.html').write_text('<html>atlas</html>', encoding='utf-8')
    (atlas_path / 'cases.json').write_text(
        json.dumps(
            {
                'configuration': {'query_count': 1000},
                'comparison_errors': [],
                'vlm_cases': [
                    {
                        'case_id': 'pq-q1',
                        'query': {'query': 'a dog'},
                        'index_family': 'pq',
                        'mechanical_cause': 'quantized_rank_displacement',
                        'flat_result': {'image_id': 1, 'file_name': 'flat.jpg', 'score': 0.9},
                        'approximate_result': {'image_id': 2, 'file_name': 'approx.jpg', 'score': 0.4},
                        'comparison': {
                            'preferred': 'flat',
                            'approximate_grade': 0,
                            'severity': 'major',
                            'visual_failure_type': 'object',
                            'reason': 'Different object.',
                        },
                    }
                ],
            }
        ),
        encoding='utf-8',
    )
    client = TestClient(
        create_comparison_app(FakeComparisonSearch(image_path), failure_output_path=atlas_path)
    )

    config = client.get('/api/failure-atlas/config').json()
    assert config['available'] is True
    assert config['case_count'] == 1
    assert config['query_count'] == 1000

    cases = client.get(
        '/api/failure-atlas/cases',
        params={'mechanical_cause': 'quantized_rank_displacement', 'approximate_grade': 0},
    ).json()['cases']
    assert cases[0]['flat_image_url'].endswith('/flat.jpg')
    assert cases[0]['visual_failure_type'] == 'object'
    assert client.get('/failure-atlas/images/flat.jpg').status_code == 200
    assert client.get('/failure-atlas/images/../cases.json').status_code == 404
    assert client.get('/failure-atlas/report').status_code == 200
    assert client.get('/failure-atlas').status_code == 200
