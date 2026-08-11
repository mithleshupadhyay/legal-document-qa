import argparse
import asyncio
import logging
from collections.abc import Sequence

from dotenv import load_dotenv

from legal_document_qa.ingestion.service import ingest_corpus
from legal_document_qa.llm.gemini import GeminiGateway
from legal_document_qa.retrieval.pinecone_store import PineconeVectorStore
from legal_document_qa.shared.config import settings
from legal_document_qa.shared.schemas.ingestion import IngestionResult

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Ingest the configured legal document corpus into Pinecone.",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Delete the configured Pinecone namespace before upserting chunks.",
    )
    return parser


async def run_ingestion(*, reset_namespace: bool) -> IngestionResult:
    settings.validate_runtime_configuration()
    embedding_gateway = GeminiGateway(settings=settings)
    vector_store = PineconeVectorStore(settings=settings)

    try:
        return await ingest_corpus(
            corpus_path=settings.corpus_path,
            namespace=settings.pinecone_namespace,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            embedding_dimension=settings.embedding_dimension,
            embedding_batch_size=settings.embedding_batch_size,
            upsert_batch_size=settings.pinecone_upsert_batch_size,
            embedding_gateway=embedding_gateway,
            vector_store=vector_store,
            reset_namespace=reset_namespace,
        )
    finally:
        try:
            await embedding_gateway.close()
        finally:
            await vector_store.close()


def main(argv: Sequence[str] | None = None) -> int:
    load_dotenv()
    parser = build_parser()
    arguments = parser.parse_args(argv)
    logging.basicConfig(
        format="%(levelname)s: %(message)s",
        level=settings.logging_level.upper(),
    )

    result = asyncio.run(run_ingestion(reset_namespace=arguments.reset))
    logger.info(
        f"[IngestionCLI] Ingested {result.chunks_upserted} chunks from "
        f"{result.documents_processed} documents into namespace={result.namespace}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
