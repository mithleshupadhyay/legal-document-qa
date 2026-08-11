import logging
from pathlib import Path
from typing import Protocol

from legal_document_qa.ingestion.chunker import chunk_documents
from legal_document_qa.ingestion.loader import load_documents
from legal_document_qa.shared.schemas.ingestion import DocumentChunk, IngestionResult

logger = logging.getLogger(__name__)


class EmbeddingGateway(Protocol):
    async def embed_documents(self, *, texts: list[str]) -> list[list[float]]:
        """Embed one bounded batch of document chunk texts."""


class VectorStore(Protocol):
    async def ensure_index(self) -> None:
        """Create or validate the configured vector index."""

    async def reset_namespace(self) -> None:
        """Delete all vectors from the configured namespace."""

    async def upsert_chunks(
        self,
        *,
        chunks: list[DocumentChunk],
        embeddings: list[list[float]],
    ) -> int:
        """Upsert one aligned batch of chunks and embeddings."""

    async def wait_for_namespace_vector_count(
        self,
        *,
        expected_count: int,
        exact: bool,
    ) -> int:
        """Wait until recent namespace writes are visible to reads."""


async def ingest_corpus(
    *,
    corpus_path: Path,
    namespace: str,
    chunk_size: int,
    chunk_overlap: int,
    embedding_dimension: int,
    embedding_batch_size: int,
    upsert_batch_size: int,
    embedding_gateway: EmbeddingGateway,
    vector_store: VectorStore,
    reset_namespace: bool = False,
) -> IngestionResult:
    """Load, chunk, embed, and upsert the configured corpus."""

    _validate_ingestion_options(
        namespace=namespace,
        embedding_dimension=embedding_dimension,
        embedding_batch_size=embedding_batch_size,
        upsert_batch_size=upsert_batch_size,
    )

    logger.info(
        f"[IngestionService] Ingestion started corpus_path={corpus_path} "
        f"namespace={namespace} reset_namespace={reset_namespace}"
    )
    documents = load_documents(corpus_path)
    if not documents:
        raise ValueError("Corpus did not contain any non-empty .md or .txt documents")

    chunks = chunk_documents(
        documents,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    if not chunks:
        raise ValueError("Corpus documents did not produce any chunks")

    await vector_store.ensure_index()
    if reset_namespace:
        logger.info(f"[IngestionService] Resetting namespace namespace={namespace}")
        await vector_store.reset_namespace()
        await vector_store.wait_for_namespace_vector_count(
            expected_count=0,
            exact=True,
        )

    chunks_upserted = 0
    pending_chunks: list[DocumentChunk] = []
    pending_embeddings: list[list[float]] = []

    for batch_start in range(0, len(chunks), embedding_batch_size):
        embedding_chunks = chunks[batch_start : batch_start + embedding_batch_size]
        embeddings = await embedding_gateway.embed_documents(
            texts=[_embedding_text(chunk) for chunk in embedding_chunks]
        )
        _validate_embeddings(
            chunks=embedding_chunks,
            embeddings=embeddings,
            expected_dimension=embedding_dimension,
        )
        pending_chunks.extend(embedding_chunks)
        pending_embeddings.extend(embeddings)

        while len(pending_chunks) >= upsert_batch_size:
            chunks_upserted += await _upsert_batch(
                vector_store=vector_store,
                chunks=pending_chunks[:upsert_batch_size],
                embeddings=pending_embeddings[:upsert_batch_size],
            )
            del pending_chunks[:upsert_batch_size]
            del pending_embeddings[:upsert_batch_size]

    if pending_chunks:
        chunks_upserted += await _upsert_batch(
            vector_store=vector_store,
            chunks=pending_chunks,
            embeddings=pending_embeddings,
        )

    await vector_store.wait_for_namespace_vector_count(
        expected_count=len(chunks),
        exact=reset_namespace,
    )

    logger.info(
        f"[IngestionService] Ingestion completed corpus_path={corpus_path} "
        f"namespace={namespace} documents={len(documents)} "
        f"chunks_upserted={chunks_upserted}"
    )
    return IngestionResult(
        corpus_path=corpus_path,
        namespace=namespace,
        documents_processed=len(documents),
        chunks_upserted=chunks_upserted,
        namespace_reset=reset_namespace,
    )


def _validate_ingestion_options(
    *,
    namespace: str,
    embedding_dimension: int,
    embedding_batch_size: int,
    upsert_batch_size: int,
) -> None:
    if not namespace.strip():
        raise ValueError("namespace must not be empty")
    if embedding_dimension < 1:
        raise ValueError("embedding_dimension must be greater than zero")
    if embedding_batch_size < 1:
        raise ValueError("embedding_batch_size must be greater than zero")
    if upsert_batch_size < 1:
        raise ValueError("upsert_batch_size must be greater than zero")


def _embedding_text(chunk: DocumentChunk) -> str:
    return f"Document: {chunk.document_title}\nSection: {chunk.section}\n\n{chunk.text}"


def _validate_embeddings(
    *,
    chunks: list[DocumentChunk],
    embeddings: list[list[float]],
    expected_dimension: int,
) -> None:
    if len(embeddings) != len(chunks):
        raise RuntimeError(
            "Embedding response count did not match document chunk count "
            f"({len(embeddings)}!={len(chunks)})"
        )

    for embedding_index, embedding in enumerate(embeddings):
        if len(embedding) != expected_dimension:
            raise RuntimeError(
                "Embedding dimension did not match configured dimension "
                f"at batch index {embedding_index} "
                f"({len(embedding)}!={expected_dimension})"
            )


async def _upsert_batch(
    *,
    vector_store: VectorStore,
    chunks: list[DocumentChunk],
    embeddings: list[list[float]],
) -> int:
    upserted_count = await vector_store.upsert_chunks(
        chunks=chunks,
        embeddings=embeddings,
    )
    if upserted_count != len(chunks):
        raise RuntimeError(
            "Vector upsert count did not match submitted chunk count "
            f"({upserted_count}!={len(chunks)})"
        )
    return upserted_count
