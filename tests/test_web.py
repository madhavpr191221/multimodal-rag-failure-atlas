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


def test_search_api_returns_primary_and_all_captions(tmp_path) -> None:
    image_path = tmp_path / 'sample.jpg'
    Image.new('RGB', (4, 4)).save(image_path)
    client = TestClient(create_app(FakeImageSearch(image_path)))

    response = client.get('/api/search', params={'caption': 'a dog', 'top_k': 1})

    assert response.status_code == 200
    result = response.json()['results'][0]
    assert result['primary_caption'] == 'Primary caption.'
    assert result['captions'] == ['Primary caption.', 'Alternative caption.']
    assert client.get(result['image_url']).status_code == 200