from pathlib import Path
from types import SimpleNamespace

import pytest

from legal_document_qa.ingestion import cli
from legal_document_qa.shared.schemas.ingestion import IngestionResult


class FakeEmbeddingGateway:
    instance: "FakeEmbeddingGateway | None" = None

    def __init__(self, *, settings: object) -> None:
        self.settings = settings
        self.closed = False
        FakeEmbeddingGateway.instance = self

    async def close(self) -> None:
        self.closed = True


class FakeVectorStore:
    instance: "FakeVectorStore | None" = None

    def __init__(self, *, settings: object) -> None:
        self.settings = settings
        self.closed = False
        FakeVectorStore.instance = self

    async def close(self) -> None:
        self.closed = True


def test_build_parser_accepts_reset_flag() -> None:
    parser = cli.build_parser()

    assert parser.parse_args([]).reset is False
    assert parser.parse_args(["--reset"]).reset is True


@pytest.mark.asyncio
async def test_run_ingestion_wires_settings_and_closes_providers(monkeypatch) -> None:
    configuration_validated = False

    def validate_runtime_configuration() -> None:
        nonlocal configuration_validated
        configuration_validated = True

    fake_settings = SimpleNamespace(
        corpus_path=Path("corpus"),
        pinecone_namespace="test-namespace",
        chunk_size=900,
        chunk_overlap=120,
        embedding_dimension=3,
        embedding_batch_size=16,
        pinecone_upsert_batch_size=100,
        validate_runtime_configuration=validate_runtime_configuration,
    )
    captured_arguments: dict[str, object] = {}

    async def fake_ingest_corpus(**kwargs) -> IngestionResult:
        captured_arguments.update(kwargs)
        return IngestionResult(
            corpus_path=Path("corpus"),
            namespace="test-namespace",
            documents_processed=2,
            chunks_upserted=5,
            namespace_reset=True,
        )

    monkeypatch.setattr(cli, "settings", fake_settings)
    monkeypatch.setattr(cli, "GeminiGateway", FakeEmbeddingGateway)
    monkeypatch.setattr(cli, "PineconeVectorStore", FakeVectorStore)
    monkeypatch.setattr(cli, "ingest_corpus", fake_ingest_corpus)

    result = await cli.run_ingestion(reset_namespace=True)

    assert configuration_validated is True
    assert result.chunks_upserted == 5
    assert captured_arguments["reset_namespace"] is True
    assert captured_arguments["namespace"] == "test-namespace"
    assert FakeEmbeddingGateway.instance is not None
    assert FakeEmbeddingGateway.instance.closed is True
    assert FakeVectorStore.instance is not None
    assert FakeVectorStore.instance.closed is True
