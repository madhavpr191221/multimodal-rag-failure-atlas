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
