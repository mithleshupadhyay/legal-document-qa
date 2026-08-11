import json
import math
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError

from legal_document_qa.llm.gemini import GeminiGateway
from legal_document_qa.shared.config import Settings
from legal_document_qa.shared.schemas.retrieval import (
    ContextGrade,
    GeneratedAnswer,
    RetrievedChunk,
)


pytestmark = pytest.mark.asyncio


class FakeGeminiModels:
    def __init__(self) -> None:
        self.embed_response: Any = SimpleNamespace(embeddings=[])
        self.generate_response: Any = SimpleNamespace(text="")
        self.embed_calls: list[dict[str, Any]] = []
        self.generate_calls: list[dict[str, Any]] = []

    async def embed_content(self, **kwargs: Any) -> Any:
        self.embed_calls.append(kwargs)
        return self.embed_response

    async def generate_content(self, **kwargs: Any) -> Any:
        self.generate_calls.append(kwargs)
        return self.generate_response


class FakeGeminiClient:
    def __init__(self) -> None:
        self.models = FakeGeminiModels()


def _settings(**overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "GEMINI_API_KEY": "test-gemini-key",
        "PINECONE_API_KEY": "test-pinecone-key",
        "EMBEDDING_DIMENSION": 128,
    }
    values.update(overrides)
    return Settings(**values)


def _retrieved_chunk(chunk_id: str) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        document_id=f"document-{chunk_id}",
        source_path=f"corpus/{chunk_id}.md",
        source_file=f"{chunk_id}.md",
        document_title=f"Document {chunk_id}",
        section="Notice period",
        chunk_index=0,
        text="Either party must give 60 days written notice.",
        content_sha256="a" * 64,
        score=0.82,
    )


def _embedding_response(*vectors: list[float]) -> Any:
    return SimpleNamespace(
        embeddings=[SimpleNamespace(values=vector) for vector in vectors]
    )


async def test_embed_documents_normalizes_vectors_and_uses_document_task() -> None:
    client = FakeGeminiClient()
    first_vector = [3.0, 4.0, *([0.0] * 126)]
    second_vector = [0.0, 5.0, *([0.0] * 126)]
    client.models.embed_response = _embedding_response(first_vector, second_vector)
    gateway = GeminiGateway(settings=_settings(), client=client)  # type: ignore[arg-type]

    embeddings = await gateway.embed_documents(texts=["first", "second"])

    assert embeddings[0][:2] == pytest.approx([0.6, 0.8])
    assert embeddings[1][1] == pytest.approx(1.0)
    assert all(
        math.sqrt(sum(value * value for value in embedding)) == pytest.approx(1.0)
        for embedding in embeddings
    )
    assert len(client.models.embed_calls) == 1
    call = client.models.embed_calls[0]
    assert call["model"] == "gemini-embedding-001"
    assert call["contents"] == ["first", "second"]
    assert call["config"].task_type == "RETRIEVAL_DOCUMENT"
    assert call["config"].output_dimensionality == 128
    assert call["config"].auto_truncate is None


async def test_embed_query_uses_question_answering_task() -> None:
    client = FakeGeminiClient()
    client.models.embed_response = _embedding_response([1.0] * 128)
    gateway = GeminiGateway(settings=_settings(), client=client)  # type: ignore[arg-type]

    embedding = await gateway.embed_query(text="What is the notice period?")

    assert len(embedding) == 128
    assert client.models.embed_calls[0]["contents"] == ["What is the notice period?"]
    assert client.models.embed_calls[0]["config"].task_type == "QUESTION_ANSWERING"


async def test_embed_documents_returns_empty_without_calling_provider() -> None:
    client = FakeGeminiClient()
    gateway = GeminiGateway(settings=_settings(), client=client)  # type: ignore[arg-type]

    embeddings = await gateway.embed_documents(texts=[])

    assert embeddings == []
    assert client.models.embed_calls == []


async def test_embed_documents_rejects_blank_input_without_provider_call() -> None:
    client = FakeGeminiClient()
    gateway = GeminiGateway(settings=_settings(), client=client)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="non-whitespace"):
        await gateway.embed_documents(texts=["valid", "  \n"])

    assert client.models.embed_calls == []


@pytest.mark.parametrize(
    ("response", "message"),
    [
        (
            _embedding_response(),
            "different number of vectors",
        ),
        (
            _embedding_response([1.0] * 127),
            "unexpected vector dimension",
        ),
    ],
)
async def test_embed_documents_validates_provider_count_and_dimension(
    response: Any,
    message: str,
) -> None:
    client = FakeGeminiClient()
    client.models.embed_response = response
    gateway = GeminiGateway(settings=_settings(), client=client)  # type: ignore[arg-type]

    with pytest.raises(RuntimeError, match=message):
        await gateway.embed_documents(texts=["document"])


async def test_embed_documents_rejects_zero_vector() -> None:
    client = FakeGeminiClient()
    client.models.embed_response = _embedding_response([0.0] * 128)
    gateway = GeminiGateway(settings=_settings(), client=client)  # type: ignore[arg-type]

    with pytest.raises(RuntimeError, match="zero vector"):
        await gateway.embed_documents(texts=["document"])


async def test_grade_context_filters_unknown_ids_and_deduplicates_known_ids() -> None:
    client = FakeGeminiClient()
    chunks = [_retrieved_chunk("chunk-1"), _retrieved_chunk("chunk-2")]
    client.models.generate_response = SimpleNamespace(
        text=ContextGrade(
            answerable=True,
            supporting_chunk_ids=[
                "chunk-1",
                "unknown-chunk",
                "chunk-2",
                "chunk-1",
            ],
            reason="Both supplied chunks contain the requested facts.",
        ).model_dump_json()
    )
    gateway = GeminiGateway(settings=_settings(), client=client)  # type: ignore[arg-type]

    grade = await gateway.grade_context(question="What happened?", chunks=chunks)

    assert grade.answerable is True
    assert grade.supporting_chunk_ids == ["chunk-1", "chunk-2"]
    assert len(client.models.generate_calls) == 1
    prompt = client.models.generate_calls[0]["contents"]
    assert '<chunk id="chunk-1"' in prompt
    assert '<chunk id="chunk-2"' in prompt
    assert client.models.generate_calls[0]["model"] == "gemini-3.5-flash"
    schema = client.models.generate_calls[0]["config"].response_schema.model_dump(
        by_alias=True,
        exclude_none=True,
    )
    assert "additionalProperties" not in json.dumps(schema)
    assert (
        client.models.generate_calls[0]["config"].thinking_config.thinking_level
        == "MINIMAL"
    )


async def test_grade_context_fails_closed_when_only_unknown_ids_are_returned() -> None:
    client = FakeGeminiClient()
    client.models.generate_response = SimpleNamespace(
        text=ContextGrade(
            answerable=True,
            supporting_chunk_ids=["invented-chunk"],
            reason="The context is sufficient.",
        ).model_dump_json()
    )
    gateway = GeminiGateway(settings=_settings(), client=client)  # type: ignore[arg-type]

    grade = await gateway.grade_context(
        question="What is the notice period?",
        chunks=[_retrieved_chunk("chunk-1")],
    )

    assert grade.answerable is False
    assert grade.supporting_chunk_ids == []
    assert grade.reason == "The grader did not identify a valid supporting chunk."


async def test_grade_context_clears_support_ids_when_answer_is_not_answerable() -> None:
    client = FakeGeminiClient()
    client.models.generate_response = SimpleNamespace(
        text=ContextGrade(
            answerable=False,
            supporting_chunk_ids=["chunk-1"],
            reason="The documents do not state a penalty.",
        ).model_dump_json()
    )
    gateway = GeminiGateway(settings=_settings(), client=client)  # type: ignore[arg-type]

    grade = await gateway.grade_context(
        question="What penalty applies?",
        chunks=[_retrieved_chunk("chunk-1")],
    )

    assert grade.answerable is False
    assert grade.supporting_chunk_ids == []


async def test_grade_context_without_chunks_fails_closed_without_provider_call() -> (
    None
):
    client = FakeGeminiClient()
    gateway = GeminiGateway(settings=_settings(), client=client)  # type: ignore[arg-type]

    grade = await gateway.grade_context(question="What happened?", chunks=[])

    assert grade.answerable is False
    assert grade.supporting_chunk_ids == []
    assert grade.reason == "No chunks were retrieved."
    assert client.models.generate_calls == []


@pytest.mark.parametrize(
    "response_text",
    ["", "not valid JSON"],
)
async def test_grade_context_provider_failures_do_not_produce_answerable_grade(
    response_text: str,
) -> None:
    client = FakeGeminiClient()
    client.models.generate_response = SimpleNamespace(text=response_text)
    gateway = GeminiGateway(settings=_settings(), client=client)  # type: ignore[arg-type]

    expected_error = RuntimeError if not response_text else ValidationError
    with pytest.raises(expected_error):
        await gateway.grade_context(
            question="What happened?",
            chunks=[_retrieved_chunk("chunk-1")],
        )


async def test_generate_answer_uses_structured_grounded_prompt() -> None:
    client = FakeGeminiClient()
    client.models.generate_response = SimpleNamespace(
        text=GeneratedAnswer(
            answer="Either party must give 60 days written notice.",
            cited_chunk_ids=["chunk-1"],
        ).model_dump_json()
    )
    gateway = GeminiGateway(settings=_settings(), client=client)  # type: ignore[arg-type]

    generated_answer = await gateway.generate_answer(
        question="What notice is required?",
        chunks=[_retrieved_chunk("chunk-1")],
    )

    assert generated_answer.cited_chunk_ids == ["chunk-1"]
    call = client.models.generate_calls[0]
    assert call["model"] == "gemini-3.6-flash"
    assert "What notice is required?" in call["contents"]
    assert '<chunk id="chunk-1"' in call["contents"]
    assert call["config"].temperature == 0.0
    assert call["config"].response_mime_type == "application/json"
    assert call["config"].thinking_config.thinking_level == "MINIMAL"
    schema = call["config"].response_schema.model_dump(
        by_alias=True,
        exclude_none=True,
    )
    assert "additionalProperties" not in json.dumps(schema)


async def test_generate_answer_requires_supporting_chunks() -> None:
    client = FakeGeminiClient()
    gateway = GeminiGateway(settings=_settings(), client=client)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="supporting chunk"):
        await gateway.generate_answer(question="What happened?", chunks=[])

    assert client.models.generate_calls == []
