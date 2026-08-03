from PIL import Image

from multimodal_rag_failure_atlas.judge import (
    OpenAISemanticJudge,
    build_semantic_judge,
    summarize_judgments,
)


class FakeResponses:
    def __init__(self, output_text):
        self.output_text = output_text
        self.kwargs = None

    def create(self, **kwargs):
        self.kwargs = kwargs
        return type('Response', (), {'output_text': self.output_text})()


class FakeClient:
    def __init__(self, output_text):
        self.responses = FakeResponses(output_text)


def test_openai_semantic_judge_merges_judgments(tmp_path) -> None:
    image_path = tmp_path / 'sample.jpg'
    Image.new('RGB', (4, 4)).save(image_path)
    client = FakeClient(
        '{"judgments":[{"rank":1,"relevance_grade":2,"label":"highly relevant","reason":"Matches the caption."}]}'
    )
    judge = OpenAISemanticJudge(model='test-model', client=client)
    results = [
        {
            'rank': 1,
            'image_id': 1,
            'file_name': 'sample.jpg',
            'path': str(image_path),
            'score': 0.75,
            'captions': [],
        }
    ]

    judged = judge.judge('a dog', results)

    assert judged[0]['semantic_grade'] == 2
    assert judged[0]['semantic_label'] == 'highly relevant'
    assert judged[0]['semantic_reason'] == 'Matches the caption.'
    assert summarize_judgments(judged)['highly_relevant'] == 1


def test_build_semantic_judge_reads_dotenv(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv('OPENAI_API_KEY', raising=False)
    monkeypatch.delenv('MMRA_JUDGE_MODEL', raising=False)
    (tmp_path / '.env').write_text(
        'OPENAI_API_KEY=from-dotenv\nMMRA_JUDGE_MODEL=test-dotenv-model\n',
        encoding='utf-8',
    )

    judge = build_semantic_judge()

    assert judge is not None
    assert judge.model == 'test-dotenv-model'


def test_build_semantic_judge_defaults_model_from_dotenv_api_key_only(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv('OPENAI_API_KEY', raising=False)
    monkeypatch.delenv('MMRA_JUDGE_MODEL', raising=False)
    (tmp_path / '.env').write_text(
        'OPENAI_API_KEY=from-dotenv\n',
        encoding='utf-8',
    )

    judge = build_semantic_judge()

    assert judge is not None
    assert judge.model == 'gpt-5.5'