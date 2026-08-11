from pathlib import Path

import pytest

from legal_document_qa.ingestion.service import ingest_corpus
from legal_document_qa.shared.schemas.ingestion import DocumentChunk


class FakeEmbeddingGateway:
    def __init__(
        self,
        *,
        dimension: int = 3,
        count_offset: int = 0,
    ) -> None:
        self.dimension = dimension
        self.count_offset = count_offset
        self.calls: list[list[str]] = []

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(texts)
        response_count = max(0, len(texts) + self.count_offset)
        return [
            [float(embedding_index)] * self.dimension
            for embedding_index in range(response_count)
        ]


class FakeVectorStore:
    def __init__(self, *, upsert_count_offset: int = 0) -> None:
        self.upsert_count_offset = upsert_count_offset
        self.ensure_index_calls = 0
        self.reset_namespace_calls = 0
        self.upsert_calls: list[tuple[list[DocumentChunk], list[list[float]]]] = []
        self.freshness_calls: list[tuple[int, bool]] = []
        self.events: list[str] = []

    async def ensure_index(self) -> None:
        self.ensure_index_calls += 1
        self.events.append("ensure_index")

    async def reset_namespace(self) -> None:
        self.reset_namespace_calls += 1
        self.events.append("reset_namespace")

    async def upsert_chunks(
        self,
        chunks: list[DocumentChunk],
        embeddings: list[list[float]],
    ) -> int:
        self.upsert_calls.append((chunks, embeddings))
        self.events.append(f"upsert:{len(chunks)}")
        return len(chunks) + self.upsert_count_offset

    async def wait_for_namespace_vector_count(
        self,
        *,
        expected_count: int,
        exact: bool,
    ) -> int:
        self.freshness_calls.append((expected_count, exact))
        comparison = "exact" if exact else "at_least"
        self.events.append(f"wait:{expected_count}:{comparison}")
        return expected_count


def build_corpus(corpus_path: Path, document_count: int = 5) -> None:
    corpus_path.mkdir()
    for document_index in range(document_count):
        (corpus_path / f"{document_index:02d}_note.txt").write_text(
            f"Fictional legal note number {document_index}.",
            encoding="utf-8",
        )


@pytest.mark.asyncio
async def test_ingest_corpus_batches_embeddings_and_upserts_with_reset(
    tmp_path: Path,
) -> None:
    corpus_path = tmp_path / "corpus"
    build_corpus(corpus_path)
    embedding_gateway = FakeEmbeddingGateway()
    vector_store = FakeVectorStore()

    result = await ingest_corpus(
        corpus_path=corpus_path,
        namespace="test-namespace",
        chunk_size=200,
        chunk_overlap=20,
        embedding_dimension=3,
        embedding_batch_size=2,
        upsert_batch_size=3,
        embedding_gateway=embedding_gateway,
        vector_store=vector_store,
        reset_namespace=True,
    )

    assert result.documents_processed == 5
    assert result.chunks_upserted == 5
    assert result.namespace == "test-namespace"
    assert result.namespace_reset is True
    assert [len(call) for call in embedding_gateway.calls] == [2, 2, 1]
    first_embedding_text = embedding_gateway.calls[0][0]
    assert first_embedding_text.startswith("Document: 00 note\nSection: 00 note\n\n")
    assert first_embedding_text.endswith("Fictional legal note number 0.")
    assert [len(chunks) for chunks, _ in vector_store.upsert_calls] == [3, 2]
    assert vector_store.events == [
        "ensure_index",
        "reset_namespace",
        "wait:0:exact",
        "upsert:3",
        "upsert:2",
        "wait:5:exact",
    ]
    for chunks, embeddings in vector_store.upsert_calls:
        assert len(chunks) == len(embeddings)
        assert all(len(embedding) == 3 for embedding in embeddings)
    first_upserted_chunk = vector_store.upsert_calls[0][0][0]
    assert first_upserted_chunk.text == "Fictional legal note number 0."


@pytest.mark.asyncio
async def test_ingest_corpus_keeps_namespace_when_reset_is_false(
    tmp_path: Path,
) -> None:
    corpus_path = tmp_path / "corpus"
    build_corpus(corpus_path, document_count=1)
    vector_store = FakeVectorStore()

    result = await ingest_corpus(
        corpus_path=corpus_path,
        namespace="test-namespace",
        chunk_size=200,
        chunk_overlap=20,
        embedding_dimension=3,
        embedding_batch_size=2,
        upsert_batch_size=3,
        embedding_gateway=FakeEmbeddingGateway(),
        vector_store=vector_store,
    )

    assert result.namespace_reset is False
    assert vector_store.ensure_index_calls == 1
    assert vector_store.reset_namespace_calls == 0
    assert vector_store.freshness_calls == [(1, False)]


@pytest.mark.asyncio
async def test_ingest_corpus_rejects_embedding_count_mismatch_before_upsert(
    tmp_path: Path,
) -> None:
    corpus_path = tmp_path / "corpus"
    build_corpus(corpus_path, document_count=2)
    vector_store = FakeVectorStore()

    with pytest.raises(RuntimeError, match="Embedding response count"):
        await ingest_corpus(
            corpus_path=corpus_path,
            namespace="test-namespace",
            chunk_size=200,
            chunk_overlap=20,
            embedding_dimension=3,
            embedding_batch_size=2,
            upsert_batch_size=3,
            embedding_gateway=FakeEmbeddingGateway(count_offset=-1),
            vector_store=vector_store,
        )

    assert vector_store.upsert_calls == []


@pytest.mark.asyncio
async def test_ingest_corpus_rejects_embedding_dimension_mismatch(
    tmp_path: Path,
) -> None:
    corpus_path = tmp_path / "corpus"
    build_corpus(corpus_path, document_count=1)
    vector_store = FakeVectorStore()

    with pytest.raises(RuntimeError, match="Embedding dimension"):
        await ingest_corpus(
            corpus_path=corpus_path,
            namespace="test-namespace",
            chunk_size=200,
            chunk_overlap=20,
            embedding_dimension=3,
            embedding_batch_size=2,
            upsert_batch_size=3,
            embedding_gateway=FakeEmbeddingGateway(dimension=2),
            vector_store=vector_store,
        )

    assert vector_store.upsert_calls == []


@pytest.mark.asyncio
async def test_ingest_corpus_rejects_partial_vector_upsert(tmp_path: Path) -> None:
    corpus_path = tmp_path / "corpus"
    build_corpus(corpus_path, document_count=1)

    with pytest.raises(RuntimeError, match="Vector upsert count"):
        await ingest_corpus(
            corpus_path=corpus_path,
            namespace="test-namespace",
            chunk_size=200,
            chunk_overlap=20,
            embedding_dimension=3,
            embedding_batch_size=2,
            upsert_batch_size=3,
            embedding_gateway=FakeEmbeddingGateway(),
            vector_store=FakeVectorStore(upsert_count_offset=-1),
        )


@pytest.mark.asyncio
async def test_ingest_corpus_does_not_reset_when_corpus_is_empty(
    tmp_path: Path,
) -> None:
    corpus_path = tmp_path / "corpus"
    corpus_path.mkdir()
    (corpus_path / "README.txt").write_text("manifest", encoding="utf-8")
    vector_store = FakeVectorStore()

    with pytest.raises(ValueError, match="did not contain"):
        await ingest_corpus(
            corpus_path=corpus_path,
            namespace="test-namespace",
            chunk_size=200,
            chunk_overlap=20,
            embedding_dimension=3,
            embedding_batch_size=2,
            upsert_batch_size=3,
            embedding_gateway=FakeEmbeddingGateway(),
            vector_store=vector_store,
            reset_namespace=True,
        )

    assert vector_store.ensure_index_calls == 0
    assert vector_store.reset_namespace_calls == 0
