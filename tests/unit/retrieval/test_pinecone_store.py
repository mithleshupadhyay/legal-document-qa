from types import SimpleNamespace
from typing import Any

import pytest
from pinecone.errors import NotFoundError

from legal_document_qa.retrieval.pinecone_store import PineconeVectorStore
from legal_document_qa.shared.config import Settings
from legal_document_qa.shared.schemas.ingestion import DocumentChunk


pytestmark = pytest.mark.asyncio


class FakePineconeIndex:
    def __init__(self) -> None:
        self.matches: list[Any] = []
        self.query_calls: list[dict[str, Any]] = []
        self.delete_calls: list[dict[str, Any]] = []
        self.delete_error: Exception | None = None
        self.upsert_calls: list[dict[str, Any]] = []
        self.upserted_count_override: int | None = None
        self.namespace_counts: list[int] = [0]
        self.describe_index_stats_calls: list[dict[str, Any]] = []
        self.closed = False

    async def query(self, **kwargs: Any) -> Any:
        self.query_calls.append(kwargs)
        return SimpleNamespace(matches=self.matches)

    async def delete(self, **kwargs: Any) -> None:
        self.delete_calls.append(kwargs)
        if self.delete_error is not None:
            raise self.delete_error

    async def upsert(self, **kwargs: Any) -> Any:
        self.upsert_calls.append(kwargs)
        upserted_count = self.upserted_count_override
        if upserted_count is None:
            upserted_count = len(kwargs["vectors"])
        return SimpleNamespace(upserted_count=upserted_count)

    async def describe_index_stats(self, **kwargs: Any) -> Any:
        self.describe_index_stats_calls.append(kwargs)
        vector_count = (
            self.namespace_counts.pop(0)
            if len(self.namespace_counts) > 1
            else self.namespace_counts[0]
        )
        namespaces = (
            {}
            if vector_count == 0
            else {"test-corpus-v1": SimpleNamespace(vector_count=vector_count)}
        )
        return SimpleNamespace(namespaces=namespaces)

    async def close(self) -> None:
        self.closed = True


class FakePineconeClient:
    def __init__(
        self,
        *,
        index_exists: bool = True,
        dimension: int = 128,
        metric: str = "cosine",
        ready: bool = True,
        host: str | None = "test-index.example.pinecone.io",
    ) -> None:
        self.index_exists = index_exists
        self.description = SimpleNamespace(
            dimension=dimension,
            metric=metric,
            status=SimpleNamespace(ready=ready),
            host=host,
        )
        self.index = FakePineconeIndex()
        self.has_index_calls: list[str] = []
        self.create_index_calls: list[dict[str, Any]] = []
        self.describe_index_calls: list[str] = []
        self.index_asyncio_calls: list[dict[str, Any]] = []
        self.closed = False

    async def has_index(self, name: str) -> bool:
        self.has_index_calls.append(name)
        return self.index_exists

    async def create_index(self, **kwargs: Any) -> None:
        self.create_index_calls.append(kwargs)

    async def describe_index(self, name: str) -> Any:
        self.describe_index_calls.append(name)
        return self.description

    def IndexAsyncio(self, **kwargs: Any) -> FakePineconeIndex:  # noqa: N802
        self.index_asyncio_calls.append(kwargs)
        return self.index

    async def close(self) -> None:
        self.closed = True


def _settings(**overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "GEMINI_API_KEY": "test-gemini-key",
        "PINECONE_API_KEY": "test-pinecone-key",
        "EMBEDDING_DIMENSION": 128,
        "PINECONE_INDEX_NAME": "test-legal-qa",
        "PINECONE_NAMESPACE": "test-corpus-v1",
        "PINECONE_CLOUD": "aws",
        "PINECONE_REGION": "us-east-1",
        "PINECONE_INDEX_READY_TIMEOUT_SECONDS": 5,
        "PROVIDER_TIMEOUT_SECONDS": 5,
        "RETRIEVAL_MIN_SCORE": 0.35,
    }
    values.update(overrides)
    return Settings(**values)


def _document_chunk(
    *,
    chunk_id: str = "chunk-1",
    chunk_index: int = 0,
) -> DocumentChunk:
    text = "Either party must give 60 days written notice."
    return DocumentChunk(
        chunk_id=chunk_id,
        document_id="document-1",
        source_path="corpus/02_employment_agreement_excerpt.md",
        source_file="02_employment_agreement_excerpt.md",
        document_title="Employment agreement excerpt",
        section="Notice period",
        chunk_index=chunk_index,
        start_char=10,
        end_char=10 + len(text),
        text=text,
        content_sha256="a" * 64,
    )


def _metadata(*, chunk_id: str = "chunk-1") -> dict[str, Any]:
    return {
        "chunk_id": chunk_id,
        "document_id": "document-1",
        "source_path": "corpus/02_employment_agreement_excerpt.md",
        "source_file": "02_employment_agreement_excerpt.md",
        "document_title": "Employment agreement excerpt",
        "section": "Notice period",
        "chunk_index": 0,
        "text": "Either party must give 60 days written notice.",
        "content_sha256": "a" * 64,
    }


async def test_ensure_index_creates_serverless_cosine_index_and_connects() -> None:
    client = FakePineconeClient(index_exists=False)
    settings = _settings()
    store = PineconeVectorStore(
        settings=settings,
        client=client,  # type: ignore[arg-type]
    )

    await store.ensure_index()

    assert client.has_index_calls == ["test-legal-qa"]
    assert len(client.create_index_calls) == 1
    create_call = client.create_index_calls[0]
    assert create_call["name"] == "test-legal-qa"
    assert create_call["dimension"] == 128
    assert create_call["metric"] == "cosine"
    assert create_call["spec"].cloud == "aws"
    assert create_call["spec"].region == "us-east-1"
    assert create_call["deletion_protection"] == "disabled"
    assert create_call["timeout"] == 5
    assert create_call["tags"] == {"application": "legal-document-qa"}
    assert client.describe_index_calls == ["test-legal-qa"]
    assert client.index_asyncio_calls == [{"host": "test-index.example.pinecone.io"}]


@pytest.mark.parametrize(
    ("dimension", "metric", "message"),
    [
        (256, "cosine", "dimension does not match"),
        (128, "dotproduct", "metric must be cosine"),
    ],
)
async def test_ensure_index_rejects_incompatible_configuration(
    dimension: int,
    metric: str,
    message: str,
) -> None:
    client = FakePineconeClient(dimension=dimension, metric=metric)
    store = PineconeVectorStore(
        settings=_settings(),
        client=client,  # type: ignore[arg-type]
    )

    with pytest.raises(RuntimeError, match=message):
        await store.ensure_index()

    assert client.index_asyncio_calls == []


async def test_ensure_index_requires_host_when_ready() -> None:
    client = FakePineconeClient(host=None)
    store = PineconeVectorStore(
        settings=_settings(),
        client=client,  # type: ignore[arg-type]
    )

    with pytest.raises(RuntimeError, match="ready but has no host"):
        await store.ensure_index()


async def test_search_uses_namespace_and_maps_metadata_and_score() -> None:
    client = FakePineconeClient()
    client.index.matches = [
        SimpleNamespace(id="chunk-1", score=1.2, metadata=_metadata()),
        SimpleNamespace(
            id="chunk-low",
            score=0.34,
            metadata=_metadata(chunk_id="chunk-low"),
        ),
    ]
    store = PineconeVectorStore(
        settings=_settings(),
        client=client,  # type: ignore[arg-type]
    )
    query_vector = [1.0] + ([0.0] * 127)

    chunks = await store.search(query_vector=query_vector, top_k=4)

    assert len(chunks) == 1
    assert chunks[0].model_dump() == {
        "chunk_id": "chunk-1",
        "document_id": "document-1",
        "source_path": "corpus/02_employment_agreement_excerpt.md",
        "source_file": "02_employment_agreement_excerpt.md",
        "document_title": "Employment agreement excerpt",
        "section": "Notice period",
        "chunk_index": 0,
        "text": "Either party must give 60 days written notice.",
        "content_sha256": "a" * 64,
        "score": 1.0,
    }
    assert client.index.query_calls == [
        {
            "vector": query_vector,
            "top_k": 4,
            "namespace": "test-corpus-v1",
            "include_values": False,
            "include_metadata": True,
            "timeout": 5.0,
        }
    ]


async def test_search_skips_malformed_metadata() -> None:
    client = FakePineconeClient()
    missing_source = _metadata(chunk_id="missing-source")
    missing_source.pop("source_path")
    mismatched_id = _metadata(chunk_id="metadata-id")
    client.index.matches = [
        SimpleNamespace(id="valid", score=0.9, metadata=_metadata(chunk_id="valid")),
        SimpleNamespace(id="missing-source", score=0.8, metadata=missing_source),
        SimpleNamespace(id="vector-id", score=0.7, metadata=mismatched_id),
    ]
    store = PineconeVectorStore(
        settings=_settings(),
        client=client,  # type: ignore[arg-type]
    )

    chunks = await store.search(query_vector=[1.0] * 128, top_k=3)

    assert [chunk.chunk_id for chunk in chunks] == ["valid"]


async def test_search_rejects_query_dimension_before_connecting() -> None:
    client = FakePineconeClient()
    store = PineconeVectorStore(
        settings=_settings(),
        client=client,  # type: ignore[arg-type]
    )

    with pytest.raises(ValueError, match="Query embedding dimension"):
        await store.search(query_vector=[1.0] * 127, top_k=3)

    assert client.has_index_calls == []
    assert client.index.query_calls == []


async def test_reset_namespace_deletes_only_configured_namespace() -> None:
    client = FakePineconeClient()
    store = PineconeVectorStore(
        settings=_settings(),
        client=client,  # type: ignore[arg-type]
    )

    await store.reset_namespace()

    assert client.index.delete_calls == [
        {
            "delete_all": True,
            "namespace": "test-corpus-v1",
            "timeout": 5.0,
        }
    ]


async def test_reset_namespace_accepts_missing_namespace_as_already_empty() -> None:
    client = FakePineconeClient()
    client.index.delete_error = NotFoundError("Namespace not found")
    store = PineconeVectorStore(
        settings=_settings(),
        client=client,  # type: ignore[arg-type]
    )

    await store.reset_namespace()

    assert len(client.index.delete_calls) == 1


async def test_wait_for_namespace_vector_count_polls_until_exact_count(
    monkeypatch,
) -> None:
    client = FakePineconeClient()
    client.index.namespace_counts = [4, 1, 0]
    store = PineconeVectorStore(
        settings=_settings(),
        client=client,  # type: ignore[arg-type]
    )
    sleep_calls: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleep_calls.append(delay)

    monkeypatch.setattr(
        "legal_document_qa.retrieval.pinecone_store.asyncio.sleep", fake_sleep
    )

    count = await store.wait_for_namespace_vector_count(
        expected_count=0,
        exact=True,
    )

    assert count == 0
    assert sleep_calls == [0.5, 0.5]
    assert client.index.describe_index_stats_calls == [
        {"timeout": 5.0},
        {"timeout": 5.0},
        {"timeout": 5.0},
    ]


async def test_wait_for_namespace_vector_count_accepts_larger_count(
    monkeypatch,
) -> None:
    client = FakePineconeClient()
    client.index.namespace_counts = [2, 7]
    store = PineconeVectorStore(
        settings=_settings(),
        client=client,  # type: ignore[arg-type]
    )

    async def fake_sleep(_delay: float) -> None:
        return None

    monkeypatch.setattr(
        "legal_document_qa.retrieval.pinecone_store.asyncio.sleep", fake_sleep
    )

    count = await store.wait_for_namespace_vector_count(
        expected_count=5,
        exact=False,
    )

    assert count == 7


async def test_wait_for_namespace_vector_count_has_bounded_deadline(
    monkeypatch,
) -> None:
    client = FakePineconeClient()
    client.index.namespace_counts = [3]
    store = PineconeVectorStore(
        settings=_settings(PROVIDER_TIMEOUT_SECONDS=5),
        client=client,  # type: ignore[arg-type]
    )
    monotonic_values = iter([10.0, 10.0, 10.0, 15.0, 15.0])

    async def fake_sleep(_delay: float) -> None:
        return None

    monkeypatch.setattr(
        "legal_document_qa.retrieval.pinecone_store.monotonic",
        lambda: next(monotonic_values),
    )
    monkeypatch.setattr(
        "legal_document_qa.retrieval.pinecone_store.asyncio.sleep",
        fake_sleep,
    )

    with pytest.raises(TimeoutError, match="last_count=3"):
        await store.wait_for_namespace_vector_count(
            expected_count=0,
            exact=True,
        )

    assert len(client.index.describe_index_stats_calls) == 2


@pytest.mark.parametrize(
    ("chunks", "embeddings", "message"),
    [
        ([_document_chunk()], [], "counts must match"),
        ([_document_chunk()], [[1.0] * 127], "dimension does not match"),
    ],
)
async def test_upsert_rejects_count_and_dimension_mismatches(
    chunks: list[DocumentChunk],
    embeddings: list[list[float]],
    message: str,
) -> None:
    client = FakePineconeClient()
    store = PineconeVectorStore(
        settings=_settings(),
        client=client,  # type: ignore[arg-type]
    )

    with pytest.raises(ValueError, match=message):
        await store.upsert_chunks(chunks=chunks, embeddings=embeddings)

    assert client.has_index_calls == []
    assert client.index.upsert_calls == []


async def test_upsert_empty_input_returns_zero_without_connecting() -> None:
    client = FakePineconeClient()
    store = PineconeVectorStore(
        settings=_settings(),
        client=client,  # type: ignore[arg-type]
    )

    count = await store.upsert_chunks(chunks=[], embeddings=[])

    assert count == 0
    assert client.has_index_calls == []


async def test_upsert_batches_vectors_with_deterministic_metadata() -> None:
    client = FakePineconeClient()
    settings = _settings(PINECONE_UPSERT_BATCH_SIZE=1)
    store = PineconeVectorStore(
        settings=settings,
        client=client,  # type: ignore[arg-type]
    )
    first_chunk = _document_chunk()
    second_chunk = _document_chunk(chunk_id="chunk-2", chunk_index=1)
    embeddings = [[1.0] * 128, [0.5] * 128]

    count = await store.upsert_chunks(
        chunks=[first_chunk, second_chunk],
        embeddings=embeddings,
    )

    assert count == 2
    assert len(client.index.upsert_calls) == 2
    first_call = client.index.upsert_calls[0]
    assert first_call["namespace"] == "test-corpus-v1"
    assert first_call["show_progress"] is False
    assert first_call["timeout"] == 5.0
    assert first_call["vectors"] == [
        {
            "id": "chunk-1",
            "values": embeddings[0],
            "metadata": {
                "chunk_id": "chunk-1",
                "document_id": "document-1",
                "source_path": "corpus/02_employment_agreement_excerpt.md",
                "source_file": "02_employment_agreement_excerpt.md",
                "document_title": "Employment agreement excerpt",
                "section": "Notice period",
                "chunk_index": 0,
                "start_char": 10,
                "end_char": 56,
                "text": "Either party must give 60 days written notice.",
                "content_sha256": "a" * 64,
                "embedding_model": "gemini-embedding-001",
                "chunking_version": "markdown-v1",
            },
        }
    ]
    assert client.index.upsert_calls[1]["vectors"][0]["metadata"] == {
        **first_call["vectors"][0]["metadata"],
        "chunk_id": "chunk-2",
        "chunk_index": 1,
    }


async def test_upsert_rejects_partial_pinecone_acknowledgement() -> None:
    client = FakePineconeClient()
    client.index.upserted_count_override = 0
    store = PineconeVectorStore(
        settings=_settings(),
        client=client,  # type: ignore[arg-type]
    )

    with pytest.raises(RuntimeError, match="acknowledged fewer vectors"):
        await store.upsert_chunks(
            chunks=[_document_chunk()],
            embeddings=[[1.0] * 128],
        )
