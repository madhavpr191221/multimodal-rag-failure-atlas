import json
from pathlib import Path

from PIL import Image

from multimodal_rag_failure_atlas.benchmark_runner import run_hard_query_benchmark


class FakeEngine:
    model_name = 'test/clip'
    seed = 17

    def __init__(self, image_path: Path) -> None:
        self.image_path = image_path
        self.images = [{'file_name': image_path.name, 'path': str(image_path)}]

    def search(self, caption: str, *, top_k: int = 5):
        results = []
        for rank in range(top_k):
            results.append(
                {
                    'image_id': rank + 1,
                    'file_name': self.image_path.name,
                    'path': str(self.image_path),
                    'score': 1.0 - rank * 0.1,
                    'captions': [f'caption {rank + 1}'],
                }
            )
        return results


class FakeSemanticJudge:
    def judge(self, query: str, results):
        judged = []
        for index, result in enumerate(results):
            grade = 2 if index == 0 else 1
            judged.append(
                {
                    **result,
                    'semantic_grade': grade,
                    'semantic_label': 'highly relevant' if grade == 2 else 'semantically close',
                    'semantic_reason': 'First result is best.' if grade == 2 else 'Related but not exact.',
                }
            )
        return judged


def test_run_hard_query_benchmark_writes_outputs(tmp_path) -> None:
    image_path = tmp_path / 'sample.jpg'
    Image.new('RGB', (4, 4)).save(image_path)

    queries_path = tmp_path / 'queries.json'
    queries_path.write_text(
        json.dumps(
            {
                'benchmark_id': 'mmra-test',
                'version': 1,
                'dataset': 'coco',
                'queries': [
                    {
                        'id': 'control-easy-001',
                        'query': 'A dog in grass',
                        'category': 'control',
                        'difficulty': 'easy',
                        'expected_failure': 'none',
                    },
                    {
                        'id': 'hard-hard-001',
                        'query': 'A person with a bat',
                        'category': 'hard',
                        'difficulty': 'hard',
                        'expected_failure': 'ambiguous_query',
                    },
                ],
            }
        ),
        encoding='utf-8',
    )

    run = run_hard_query_benchmark(
        FakeEngine(image_path),
        queries_path=queries_path,
        output_directory=tmp_path / 'outputs',
        top_k=2,
        semantic_judge=FakeSemanticJudge(),
    )

    assert run.summary['query_count'] == 2
    assert run.summary['judged_result_count'] == 4
    assert run.summary['highly_relevant'] == 2
    assert run.summary['semantically_close'] == 2
    assert run.summary['irrelevant'] == 0
    assert run.results_path.exists()
    assert run.summary_path.exists()
    assert run.report_path.exists()
    assert run.json_path.exists()
    assert (run.output_directory / 'images' / image_path.name).exists()
    summary_payload = json.loads(run.summary_path.read_text(encoding='utf-8'))
    assert summary_payload['query_count'] == 2
    assert 'src="images/sample.jpg"' in run.report_path.read_text(encoding='utf-8')
