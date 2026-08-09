from __future__ import annotations

import base64
import math
import mimetypes
import os
from pathlib import Path
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, ValidationError

try:
    from openai import AsyncOpenAI, OpenAI
except ImportError:  # pragma: no cover - optional dependency during local edits
    AsyncOpenAI = None
    OpenAI = None


GRADE_LABELS = {
    0: 'irrelevant',
    1: 'semantically close',
    2: 'highly relevant',
}


class RankedJudgment(BaseModel):
    rank: int = Field(ge=1)
    relevance_grade: Literal[0, 1, 2]
    label: Literal['irrelevant', 'semantically close', 'highly relevant']
    reason: str = Field(min_length=1, max_length=300)


class SemanticJudgmentResponse(BaseModel):
    judgments: list[RankedJudgment] = Field(min_length=1)


class FailureAuditResponse(BaseModel):
    preferred: Literal['flat', 'approximate', 'tie']
    approximate_grade: Literal[0, 1, 2]
    severity: Literal['harmless', 'minor', 'major']
    visual_failure_type: Literal[
        'object',
        'action',
        'attribute',
        'count',
        'relation',
        'context',
        'fine_detail',
        'other',
    ]
    reason: str = Field(min_length=1, max_length=400)


class GenerationJudgment(BaseModel):
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True)

    query_fidelity: int = Field(ge=1, le=5)
    query_fidelity_reason: str = Field(min_length=1, max_length=600)
    attribute_relation_fidelity: int = Field(ge=1, le=5)
    attribute_relation_fidelity_reason: str = Field(min_length=1, max_length=600)
    visual_coherence: int = Field(ge=1, le=5)
    visual_coherence_reason: str = Field(min_length=1, max_length=600)
    unsupported_details: list[str] = Field(default_factory=list, max_length=20)
    contradictions: list[str] = Field(default_factory=list, max_length=20)
    overall_reason: str = Field(min_length=1, max_length=600)


class GenerationFailureAudit(BaseModel):
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True)

    failure_category: Literal[
        'retrieval_context_mismatch',
        'attribute_loss',
        'action_or_relation_loss',
        'count_loss',
        'caption_contamination',
        'generation_artifact',
        'judge_ambiguity',
        'no_clear_failure',
    ]
    severity: Literal['minor', 'moderate', 'major']
    reason: str = Field(min_length=1, max_length=600)
    retrieval_evidence: str = Field(min_length=1, max_length=400)
    generation_evidence: str = Field(min_length=1, max_length=400)
    confidence: Literal['low', 'medium', 'high']


class SemanticJudge(Protocol):
    def judge(
        self,
        query: str,
        results: list[dict[str, object]],
    ) -> list[dict[str, object]]:
        raise NotImplementedError


def describe_grade(grade: int) -> str:
    return GRADE_LABELS.get(grade, 'unknown')


def _load_dotenv() -> None:
    env_path = Path.cwd() / '.env'
    if not env_path.exists():
        return

    for raw_line in env_path.read_text(encoding='utf-8').splitlines():
        line = raw_line.strip()
        if not line or line.startswith('#'):
            continue
        if line.startswith('export '):
            line = line[len('export '):].strip()
        if '=' not in line:
            continue
        key, value = line.split('=', 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def _image_data_url(path: Path) -> str:
    mime_type, _ = mimetypes.guess_type(path.name)
    if mime_type is None:
        mime_type = 'image/jpeg'
    encoded = base64.b64encode(path.read_bytes()).decode('ascii')
    return f'data:{mime_type};base64,{encoded}'


def _image_bytes_data_url(image_bytes: bytes, mime_type: str) -> str:
    encoded = base64.b64encode(image_bytes).decode('ascii')
    return f'data:{mime_type};base64,{encoded}'


def _response_was_truncated(response: object) -> bool:
    if getattr(response, 'status', None) != 'incomplete':
        return False
    incomplete_details = getattr(response, 'incomplete_details', None)
    return getattr(incomplete_details, 'reason', None) == 'max_output_tokens'


def _parsed_response(response: object, response_model: type[BaseModel]) -> BaseModel:
    parsed = getattr(response, 'output_parsed', None)
    if parsed is not None:
        return parsed
    for output in getattr(response, 'output', []):
        for item in getattr(output, 'content', []):
            parsed = getattr(item, 'parsed', None)
            if parsed is not None:
                return parsed
    raw = getattr(response, 'output_text', '')
    if not raw:
        raise RuntimeError('structured response did not contain parsed output')
    return response_model.model_validate_json(raw)


def _request_structured(
    responses: object,
    *,
    model: str,
    input_payload: list[dict[str, object]],
    max_output_tokens: int,
    response_model: type[BaseModel],
) -> tuple[object, BaseModel]:
    response = responses.parse(
        model=model,
        input=input_payload,
        max_output_tokens=max_output_tokens,
        text_format=response_model,
    )
    return response, _parsed_response(response, response_model)


async def _request_structured_async(
    responses: object,
    *,
    model: str,
    input_payload: list[dict[str, object]],
    max_output_tokens: int,
    response_model: type[BaseModel],
) -> tuple[object, BaseModel]:
    response = await responses.parse(
        model=model,
        input=input_payload,
        max_output_tokens=max_output_tokens,
        text_format=response_model,
    )
    return response, _parsed_response(response, response_model)


def merge_judgments(
    results: list[dict[str, object]],
    judgments: list[RankedJudgment],
) -> list[dict[str, object]]:
    judgments_by_rank = {judgment.rank: judgment for judgment in judgments}
    merged: list[dict[str, object]] = []
    for index, result in enumerate(results, start=1):
        rank = int(result.get('rank', index))
        judgment = judgments_by_rank.get(rank)
        merged.append(
            {
                **result,
                'semantic_grade': judgment.relevance_grade if judgment else None,
                'semantic_label': describe_grade(judgment.relevance_grade) if judgment else None,
                'semantic_reason': judgment.reason if judgment else None,
            }
        )
    return merged


def summarize_judgments(results: list[dict[str, object]]) -> dict[str, object]:
    judged_results = [result for result in results if result.get('semantic_grade') is not None]
    grade_counts = {grade: 0 for grade in GRADE_LABELS}
    for result in judged_results:
        grade = int(result['semantic_grade'])
        grade_counts[grade] = grade_counts.get(grade, 0) + 1
    mean_grade = (
        sum(int(result['semantic_grade']) for result in judged_results) / len(judged_results)
        if judged_results
        else None
    )
    return {
        'judged_results': len(judged_results),
        'highly_relevant': grade_counts.get(2, 0),
        'semantically_close': grade_counts.get(1, 0),
        'irrelevant': grade_counts.get(0, 0),
        'mean_grade': mean_grade,
    }


def semantic_ndcg(results: list[dict[str, object]]) -> float | None:
    judged_results = [result for result in results if result.get('semantic_grade') is not None]
    if not judged_results:
        return None

    gains = [2 ** int(result['semantic_grade']) - 1 for result in judged_results]
    dcg = sum(gain / math.log2(rank + 2) for rank, gain in enumerate(gains))
    ideal_gains = sorted(gains, reverse=True)
    idcg = sum(gain / math.log2(rank + 2) for rank, gain in enumerate(ideal_gains))
    if idcg == 0:
        return 0.0
    return dcg / idcg


class OpenAISemanticJudge:
    def __init__(
        self,
        *,
        model: str | None = None,
        api_key: str | None = None,
        client: object | None = None,
        async_client: object | None = None,
    ) -> None:
        if client is not None:
            self.client = client
        else:
            if OpenAI is None:
                raise RuntimeError('openai is not installed')
            self.client = OpenAI(api_key=api_key)
        if async_client is not None:
            self.async_client = async_client
        elif client is None and AsyncOpenAI is not None:
            self.async_client = AsyncOpenAI(api_key=api_key)
        else:
            self.async_client = None
        self.model = model or os.environ.get('MMRA_JUDGE_MODEL', 'gpt-5.5')

    def judge(
        self,
        query: str,
        results: list[dict[str, object]],
    ) -> list[dict[str, object]]:
        if not results:
            return []

        ranked_results: list[dict[str, object]] = [
            {
                **result,
                'rank': int(result.get('rank', index)),
            }
            for index, result in enumerate(results, start=1)
        ]

        instructions = [
            'You are judging semantic relevance between a caption and retrieved images.',
            'Inspect the image pixels. Do not rely on filenames or similarity scores.',
            'Return JSON with one judgment per candidate, ordered by rank.',
            'Use this rubric:',
            '2 = highly relevant',
            '1 = semantically close but not exact',
            '0 = irrelevant',
            'Each judgment must include rank, relevance_grade, label, and reason.',
            'Keep the reason short and concrete.',
        ]
        content: list[dict[str, object]] = [
            {'type': 'input_text', 'text': '\n'.join(instructions)},
            {'type': 'input_text', 'text': f'Query caption: {query}'},
        ]
        for result in ranked_results:
            path = Path(str(result['path']))
            content.append(
                {
                    'type': 'input_text',
                    'text': f"Candidate rank {int(result['rank'])}: {result['file_name']}",
                }
            )
            content.append(
                {
                    'type': 'input_image',
                    'image_url': _image_data_url(path),
                }
            )

        def request_judgment(max_output_tokens: int) -> tuple[object, SemanticJudgmentResponse]:
            print(
                f'  judge request: {len(ranked_results)} images, max_output_tokens={max_output_tokens}',
                flush=True,
            )
            response, parsed = _request_structured(
                self.client.responses,  # type: ignore[attr-defined]
                model=self.model,
                input_payload=[{'role': 'user', 'content': content}],
                max_output_tokens=max_output_tokens,
                response_model=SemanticJudgmentResponse,
            )
            print('  judge response received', flush=True)
            return response, parsed  # type: ignore[return-value]

        try:
            response, parsed = request_judgment(2000)
        except Exception as first_error:
            try:
                response, parsed = request_judgment(4000)
            except Exception as error:
                raise RuntimeError('semantic judge structured response failed twice') from error
        if getattr(response, 'status', None) == 'incomplete':
            incomplete_details = getattr(response, 'incomplete_details', None)
            if getattr(incomplete_details, 'reason', None) == 'max_output_tokens':
                _, parsed = request_judgment(4000)

        if len(parsed.judgments) != len(ranked_results):
            raise RuntimeError('semantic judge returned the wrong number of judgments')

        expected_ranks = [int(result['rank']) for result in ranked_results]
        returned_ranks = [judgment.rank for judgment in parsed.judgments]
        if expected_ranks != returned_ranks:
            raise RuntimeError('semantic judge returned judgments out of order')

        return merge_judgments(ranked_results, parsed.judgments)

    async def judge_async(
        self,
        query: str,
        results: list[dict[str, object]],
    ) -> list[dict[str, object]]:
        if not results:
            return []
        if len(results) != 1:
            raise ValueError('async semantic judging requires exactly one image per request')
        if self.async_client is None:
            raise RuntimeError('async OpenAI client is unavailable')

        ranked_results = [{**results[0], 'rank': 1}]
        result = ranked_results[0]
        instructions = [
            'Judge semantic relevance between the caption and the retrieved image.',
            'Inspect the image pixels. Ignore filenames and similarity scores.',
            'Use 2 for highly relevant, 1 for semantically close, and 0 for irrelevant.',
            'Return one JSON judgment with rank, relevance_grade, label, and reason.',
            'Keep the reason short and concrete.',
        ]
        content: list[dict[str, object]] = [
            {'type': 'input_text', 'text': '\n'.join(instructions)},
            {'type': 'input_text', 'text': f'Query caption: {query}'},
            {
                'type': 'input_image',
                'image_url': _image_data_url(Path(str(result['path']))),
            },
        ]

        async def request_judgment(
            max_output_tokens: int,
        ) -> tuple[object, SemanticJudgmentResponse]:
            return await _request_structured_async(
                self.async_client.responses,  # type: ignore[attr-defined]
                model=self.model,
                input_payload=[{'role': 'user', 'content': content}],
                max_output_tokens=max_output_tokens,
                response_model=SemanticJudgmentResponse,
            )

        try:
            response, parsed = await request_judgment(1000)
        except Exception as first_error:
            try:
                response, parsed = await request_judgment(2000)
            except Exception as error:
                raise RuntimeError('semantic judge structured response failed twice') from error
        if _response_was_truncated(response):
            _, parsed = await request_judgment(2000)

        if len(parsed.judgments) != 1 or parsed.judgments[0].rank != 1:
            raise RuntimeError('semantic judge must return exactly one rank-1 judgment')
        return merge_judgments(ranked_results, parsed.judgments)

    async def judge_image_async(
        self,
        query_image: bytes,
        results: list[dict[str, object]],
        *,
        query_mime_type: str = 'image/jpeg',
    ) -> list[dict[str, object]]:
        if not results:
            return []
        if len(results) != 1:
            raise ValueError('async semantic judging requires exactly one image per request')
        if self.async_client is None:
            raise RuntimeError('async OpenAI client is unavailable')

        ranked_results = [{**results[0], 'rank': 1}]
        result = ranked_results[0]
        instructions = [
            'Judge semantic visual similarity between a query image and a retrieved image.',
            'Inspect both image pixels. Ignore filenames and similarity scores.',
            'Use 2 for highly relevant, 1 for semantically close, and 0 for irrelevant.',
            'Highly relevant means the images depict substantially similar objects, actions, or scene content.',
            'Return one JSON judgment with rank, relevance_grade, label, and reason.',
            'Keep the reason short and concrete.',
        ]
        content: list[dict[str, object]] = [
            {'type': 'input_text', 'text': '\n'.join(instructions)},
            {
                'type': 'input_image',
                'image_url': _image_bytes_data_url(query_image, query_mime_type),
            },
            {
                'type': 'input_image',
                'image_url': _image_data_url(Path(str(result['path']))),
            },
        ]

        async def request_judgment(
            max_output_tokens: int,
        ) -> tuple[object, SemanticJudgmentResponse]:
            return await _request_structured_async(
                self.async_client.responses,  # type: ignore[attr-defined]
                model=self.model,
                input_payload=[{'role': 'user', 'content': content}],
                max_output_tokens=max_output_tokens,
                response_model=SemanticJudgmentResponse,
            )

        try:
            response, parsed = await request_judgment(1000)
        except Exception as first_error:
            try:
                response, parsed = await request_judgment(2000)
            except Exception as error:
                raise RuntimeError('semantic judge structured response failed twice') from error
        if _response_was_truncated(response):
            _, parsed = await request_judgment(2000)

        if len(parsed.judgments) != 1 or parsed.judgments[0].rank != 1:
            raise RuntimeError('semantic judge must return exactly one rank-1 judgment')
        return merge_judgments(ranked_results, parsed.judgments)

    def judge_generated_image(
        self,
        query: str,
        image_path: str | Path,
    ) -> dict[str, object]:
        instructions = [
            'Judge the generated image against the original query caption.',
            'Inspect the image pixels. Do not compare it to any source image.',
            'Do not use filenames, model names, or metadata.',
            'Use scores from 1 to 5:',
            '1 = clearly fails, 2 = mostly wrong, 3 = partially correct,',
            '4 = mostly correct, 5 = strongly correct.',
            'Score query fidelity, attribute/relation fidelity, and visual coherence separately.',
            'List concrete unsupported details and contradictions.',
            'Return only the requested structured response.',
        ]
        content: list[dict[str, object]] = [
            {'type': 'input_text', 'text': '\n'.join(instructions)},
            {'type': 'input_text', 'text': f'Original query caption: {query}'},
            {'type': 'input_image', 'image_url': _image_data_url(Path(image_path))},
        ]
        response, parsed = _request_structured(
            self.client.responses,  # type: ignore[attr-defined]
            model=self.model,
            input_payload=[{'role': 'user', 'content': content}],
            max_output_tokens=2000,
            response_model=GenerationJudgment,
        )
        if getattr(response, 'status', None) == 'incomplete':
            _, parsed = _request_structured(
                self.client.responses,  # type: ignore[attr-defined]
                model=self.model,
                input_payload=[{'role': 'user', 'content': content}],
                max_output_tokens=4000,
                response_model=GenerationJudgment,
            )
        return parsed.model_dump()

    def audit_generated_failure(
        self,
        query: str,
        retrieved_captions: list[str],
        image_path: str | Path,
        generation_judgment: dict[str, object],
    ) -> dict[str, object]:
        instructions = [
            'Analyze a generated-image failure in a retrieval-conditioned generation pipeline.',
            'Inspect the generated image pixels and the retrieved captions.',
            'Use the original query and the existing scores as context, not as unquestionable truth.',
            'Choose exactly one failure category from this list:',
            'retrieval_context_mismatch: retrieved captions do not describe the query.',
            'attribute_loss: an object attribute such as color, size, or identity is wrong or missing.',
            'action_or_relation_loss: an action or spatial relationship is wrong or missing.',
            'count_loss: the number of requested objects is wrong or unclear.',
            'caption_contamination: an unrelated retrieved caption appears to steer the result.',
            'generation_artifact: context is adequate but the image has a visual or anatomical failure.',
            'judge_ambiguity: the evidence is too ambiguous for a confident category.',
            'no_clear_failure: the image is acceptable despite a low or borderline score.',
            'Do not claim that a particular index mechanically caused the failure.',
            'Separate evidence about retrieved captions from evidence about the generated image.',
            'Return only the requested structured response.',
        ]
        captions = '\n'.join(
            f'{index}. {caption}'
            for index, caption in enumerate(retrieved_captions, start=1)
        )
        content: list[dict[str, object]] = [
            {'type': 'input_text', 'text': '\n'.join(instructions)},
            {'type': 'input_text', 'text': f'Original query caption: {query}'},
            {'type': 'input_text', 'text': f'Retrieved captions:\n{captions}'},
            {
                'type': 'input_text',
                'text': f'Existing generation judgment:\n{generation_judgment}',
            },
            {'type': 'input_image', 'image_url': _image_data_url(Path(image_path))},
        ]
        _, parsed = _request_structured(
            self.client.responses,  # type: ignore[union-attr]
            model=self.model,
            input_payload=[{'role': 'user', 'content': content}],
            max_output_tokens=2000,
            response_model=GenerationFailureAudit,
        )
        return parsed.model_dump()


def build_semantic_judge(model: str | None = None) -> SemanticJudge | None:
    _load_dotenv()
    model_name = model or os.environ.get('MMRA_JUDGE_MODEL') or 'gpt-5.5'
    api_key = os.environ.get('OPENAI_API_KEY')
    if not api_key:
        return None
    return OpenAISemanticJudge(model=model_name, api_key=api_key)
