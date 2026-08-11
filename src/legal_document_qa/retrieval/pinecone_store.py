import asyncio
import logging
from collections.abc import Sequence
from time import monotonic
from typing import Any

from pinecone import PineconeAsyncio, ServerlessSpec
from pinecone.async_client.async_index import AsyncIndex
from pinecone.errors import NotFoundError
from pydantic import ValidationError

from legal_document_qa.shared.config import Settings
from legal_document_qa.shared.config import settings as default_settings
from legal_document_qa.shared.schemas.ingestion import DocumentChunk
from legal_document_qa.shared.schemas.retrieval import RetrievedChunk

logger = logging.getLogger(__name__)

DATA_FRESHNESS_POLL_INTERVAL_SECONDS = 0.5


class PineconeVectorStore:
    def __init__(
        self,
        *,
        settings: Settings = default_settings,
        client: PineconeAsyncio | None = None,
    ) -> None:
        self._settings = settings
        self._owns_client = client is None
        self._client = client or PineconeAsyncio(
            api_key=settings.pinecone_api_key.get_secret_value(),
            timeout=float(settings.provider_timeout_seconds),
        )
        self._index: AsyncIndex | None = None

    async def close(self) -> None:
        if self._index is not None:
            await self._index.close()
            self._index = None
        if self._owns_client:
            await self._client.close()

    async def ensure_index(self) -> None:
        index_name = self._settings.pinecone_index_name
        if not await self._client.has_index(index_name):
            logger.info(
                f"[Pinecone] Creating index name={index_name} "
                f"dimension={self._settings.embedding_dimension}"
            )
            await self._client.create_index(
                name=index_name,
                dimension=self._settings.embedding_dimension,
                metric="cosine",
                spec=ServerlessSpec(
                    cloud=self._settings.pinecone_cloud,
                    region=self._settings.pinecone_region,
                ),
                deletion_protection="disabled",
                timeout=self._settings.pinecone_index_ready_timeout_seconds,
                tags={"application": "legal-document-qa"},
            )

        deadline = monotonic() + self._settings.pinecone_index_ready_timeout_seconds
        while True:
            description = await self._client.describe_index(index_name)
            self._validate_index_configuration(
                dimension=description.dimension,
                metric=description.metric,
            )
            if description.status.ready:
                if not description.host:
                    raise RuntimeError("Pinecone index is ready but has no host")
                if self._index is None:
                    self._index = self._client.IndexAsyncio(host=description.host)
                return
            if monotonic() >= deadline:
                raise TimeoutError("Pinecone index did not become ready before timeout")
            await asyncio.sleep(1)

    async def reset_namespace(self) -> None:
        index = await self._get_index()
        logger.info(
            f"[Pinecone] Resetting namespace={self._settings.pinecone_namespace}"
        )
        try:
            await index.delete(
                delete_all=True,
                namespace=self._settings.pinecone_namespace,
                timeout=float(self._settings.provider_timeout_seconds),
            )
        except NotFoundError:
            logger.info(
                f"[Pinecone] Namespace already empty "
                f"namespace={self._settings.pinecone_namespace}"
            )

    async def upsert_chunks(
        self,
        *,
        chunks: list[DocumentChunk],
        embeddings: list[list[float]],
    ) -> int:
        if len(chunks) != len(embeddings):
            raise ValueError("Chunk and embedding counts must match")
        if any(
            len(embedding) != self._settings.embedding_dimension
            for embedding in embeddings
        ):
            raise ValueError("Embedding dimension does not match index configuration")
        if not chunks:
            return 0

        index = await self._get_index()
        vectors = [
            {
                "id": chunk.chunk_id,
                "values": embedding,
                "metadata": _chunk_metadata(
                    chunk=chunk,
                    embedding_model=self._settings.gemini_embedding_model,
                ),
            }
            for chunk, embedding in zip(chunks, embeddings, strict=True)
        ]

        batch_size = self._settings.pinecone_upsert_batch_size
        upserted_count = 0
        for start in range(0, len(vectors), batch_size):
            batch = vectors[start : start + batch_size]
            response = await index.upsert(
                vectors=batch,
                namespace=self._settings.pinecone_namespace,
                show_progress=False,
                timeout=float(self._settings.provider_timeout_seconds),
            )
            upserted_count += response.upserted_count

        if upserted_count != len(chunks):
            raise RuntimeError("Pinecone acknowledged fewer vectors than were provided")
        return upserted_count

    async def search(
        self,
        *,
        query_vector: Sequence[float],
        top_k: int,
    ) -> list[RetrievedChunk]:
        if len(query_vector) != self._settings.embedding_dimension:
            raise ValueError("Query embedding dimension does not match the index")

        index = await self._get_index()
        response = await index.query(
            vector=query_vector,
            top_k=top_k,
            namespace=self._settings.pinecone_namespace,
            include_values=False,
            include_metadata=True,
            timeout=float(self._settings.provider_timeout_seconds),
        )

        chunks: list[RetrievedChunk] = []
        for match in response.matches:
            if match.score < self._settings.retrieval_min_score:
                continue
            try:
                chunks.append(_retrieved_chunk_from_match(match=match))
            except (TypeError, ValueError, ValidationError) as error:
                logger.warning(
                    f"[Pinecone] Skipping malformed match id={match.id} "
                    f"error={type(error).__name__}"
                )

        logger.info(
            f"[Pinecone] Search completed "
            f"namespace={self._settings.pinecone_namespace} "
            f"matches={len(chunks)} top_k={top_k}"
        )
        return chunks

    async def namespace_vector_count(self) -> int:
        index = await self._get_index()
        response = await index.describe_index_stats(
            timeout=float(self._settings.provider_timeout_seconds)
        )
        namespaces = response.namespaces or {}
        namespace = namespaces.get(self._settings.pinecone_namespace)
        return 0 if namespace is None else namespace.vector_count

    async def wait_for_namespace_vector_count(
        self,
        *,
        expected_count: int,
        exact: bool,
    ) -> int:
        if expected_count < 0:
            raise ValueError("expected_count cannot be negative")

        deadline = monotonic() + self._settings.provider_timeout_seconds
        comparison = "exactly" if exact else "at least"
        last_count = -1

        while True:
            last_count = await self.namespace_vector_count()
            count_is_visible = (
                last_count == expected_count if exact else last_count >= expected_count
            )
            if count_is_visible:
                logger.info(
                    f"[Pinecone] Namespace freshness confirmed "
                    f"namespace={self._settings.pinecone_namespace} "
                    f"vector_count={last_count}"
                )
                return last_count

            remaining_seconds = deadline - monotonic()
            if remaining_seconds <= 0:
                raise TimeoutError(
                    "Pinecone namespace did not contain "
                    f"{comparison} {expected_count} vectors before timeout "
                    f"(last_count={last_count})"
                )
            await asyncio.sleep(
                min(DATA_FRESHNESS_POLL_INTERVAL_SECONDS, remaining_seconds)
            )

    async def check_index_readiness(self) -> tuple[bool, str]:
        index_name = self._settings.pinecone_index_name
        if not await self._client.has_index(index_name):
            return False, "Pinecone index does not exist; run ingestion first"

        description = await self._client.describe_index(index_name)
        self._validate_index_configuration(
            dimension=description.dimension,
            metric=description.metric,
        )
        if not description.status.ready:
            return False, f"Pinecone index state is {description.status.state}"
        return True, "Pinecone index is ready"

    async def _get_index(self) -> AsyncIndex:
        if self._index is None:
            await self.ensure_index()
        if self._index is None:
            raise RuntimeError("Pinecone index client was not initialized")
        return self._index

    def _validate_index_configuration(
        self,
        *,
        dimension: int | None,
        metric: str,
    ) -> None:
        if dimension != self._settings.embedding_dimension:
            raise RuntimeError(
                "Pinecone index dimension does not match EMBEDDING_DIMENSION"
            )
        if metric != "cosine":
            raise RuntimeError("Pinecone index metric must be cosine")


def _chunk_metadata(
    *,
    chunk: DocumentChunk,
    embedding_model: str,
) -> dict[str, str | int]:
    return {
        "chunk_id": chunk.chunk_id,
        "document_id": chunk.document_id,
        "source_path": chunk.source_path,
        "source_file": chunk.source_file,
        "document_title": chunk.document_title,
        "section": chunk.section,
        "chunk_index": chunk.chunk_index,
        "start_char": chunk.start_char,
        "end_char": chunk.end_char,
        "text": chunk.text,
        "content_sha256": chunk.content_sha256,
        "embedding_model": embedding_model,
        "chunking_version": "markdown-v1",
    }


def _retrieved_chunk_from_match(*, match: Any) -> RetrievedChunk:
    metadata = match.metadata or {}
    chunk_id = _required_metadata_string(metadata=metadata, key="chunk_id")
    if chunk_id != match.id:
        raise ValueError("Pinecone vector ID and chunk_id metadata differ")

    return RetrievedChunk(
        chunk_id=chunk_id,
        document_id=_required_metadata_string(metadata=metadata, key="document_id"),
        source_path=_required_metadata_string(metadata=metadata, key="source_path"),
        source_file=_required_metadata_string(metadata=metadata, key="source_file"),
        document_title=_required_metadata_string(
            metadata=metadata,
            key="document_title",
        ),
        section=_required_metadata_string(metadata=metadata, key="section"),
        chunk_index=int(metadata["chunk_index"]),
        text=_required_metadata_string(metadata=metadata, key="text"),
        content_sha256=_required_metadata_string(
            metadata=metadata,
            key="content_sha256",
        ),
        score=max(-1.0, min(1.0, float(match.score))),
    )


def _required_metadata_string(*, metadata: dict[str, Any], key: str) -> str:
    value = metadata.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Pinecone match metadata is missing {key}")
    return value
