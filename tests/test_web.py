from fastapi.testclient import TestClient
from PIL import Image

from multimodal_rag_failure_atlas.web import create_app


class FakeImageSearch:
    def __init__(self, image_path):
        self.images = [{'file_name': 'sample.jpg', 'path': str(image_path)}]
        self.model_name = 'test/clip'
        self.seed = 17

    def search(self, caption: str, *, top_k: int = 5):
        return [
            {
                'image_id': 1,
                'file_name': 'sample.jpg',
                'path': self.images[0]['path'],
                'score': 0.75,
                'captions': ['Primary caption.', 'Alternative caption.'],
            }
        ]


class FakeSemanticJudge:
    model = 'test/judge'

    def judge(self, query: str, results):
        return [
            {
                **result,
                'semantic_grade': 2,
                'semantic_label': 'highly relevant',
                'semantic_reason': 'The image matches the caption well.',
            }
            for result in results
        ]


def test_search_api_returns_retrieval_only_and_judge_api_returns_semantics(tmp_path) -> None:
    image_path = tmp_path / 'sample.jpg'
    Image.new('RGB', (4, 4)).save(image_path)
    client = TestClient(
        create_app(
            FakeImageSearch(image_path),
            semantic_judge=FakeSemanticJudge(),
        )
    )

    search_response = client.get('/api/search', params={'caption': 'a dog', 'top_k': 1})
    assert search_response.status_code == 200
    search_payload = search_response.json()
    assert search_payload['judge']['enabled'] is True
    assert search_payload['judge']['model'] == 'test/judge'
    assert search_payload['semantic_summary'] is None
    search_result = search_payload['results'][0]
    assert search_result['semantic_grade'] is None
    assert search_result['semantic_label'] is None
    assert search_result['semantic_reason'] is None
    assert search_result['primary_caption'] == 'Primary caption.'
    assert search_result['captions'] == ['Primary caption.', 'Alternative caption.']
    assert client.get(search_result['image_url']).status_code == 200

    judge_response = client.get('/api/judge', params={'caption': 'a dog', 'top_k': 1})
    assert judge_response.status_code == 200
    judge_payload = judge_response.json()
    assert judge_payload['judge']['enabled'] is True
    assert judge_payload['judge']['model'] == 'test/judge'
    assert judge_payload['semantic_summary']['highly_relevant'] == 1
    judge_result = judge_payload['results'][0]
    assert judge_result['semantic_grade'] == 2
    assert judge_result['semantic_label'] == 'highly relevant'
    assert judge_result['semantic_reason'] == 'The image matches the caption well.'



def test_benchmark_status_and_report_are_exposed(tmp_path, monkeypatch) -> None:
    image_path = tmp_path / 'sample.jpg'
    Image.new('RGB', (4, 4)).save(image_path)
    outputs_directory = tmp_path / 'outputs' / 'phase2'
    outputs_directory.mkdir(parents=True)
    (outputs_directory / 'summary.json').write_text(
        '{"query_count": 2, "result_count": 4, "judged_result_count": 4, "highly_relevant": 1, "semantically_close": 2, "irrelevant": 1, "mean_semantic_ndcg_at_k": 0.875}',
        encoding='utf-8',
    )
    (outputs_directory / 'report.html').write_text('<html><body>benchmark</body></html>', encoding='utf-8')
    images_directory = outputs_directory / 'images'
    images_directory.mkdir()
    (images_directory / 'sample.jpg').write_bytes(image_path.read_bytes())
    monkeypatch.chdir(tmp_path)

    client = TestClient(create_app(FakeImageSearch(image_path)))

    status_response = client.get('/api/benchmark/status')
    assert status_response.status_code == 200
    status_payload = status_response.json()
    assert status_payload['available'] is True
    assert status_payload['summary']['query_count'] == 2

    report_response = client.get('/benchmark/report')
    assert report_response.status_code == 200
    assert 'benchmark' in report_response.text

    image_response = client.get('/benchmark/images/sample.jpg')
    assert image_response.status_code == 200
