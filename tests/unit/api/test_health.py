from types import SimpleNamespace

import pytest
from fastapi import Response
from fastapi.testclient import TestClient

from legal_document_qa import main as main_module
from legal_document_qa.api import health
from legal_document_qa.main import app
from legal_document_qa.shared.config import Settings


def test_health_reports_process_as_healthy() -> None:
    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
    assert response.json()["dependencies"] == {}


def test_liveness_reports_uptime() -> None:
    with TestClient(app) as client:
        response = client.get("/liveness")

    assert response.status_code == 200
    assert response.json()["status"] == "alive"
    assert response.json()["uptime_seconds"] >= 0


def test_readiness_fails_safely_without_credentials(monkeypatch) -> None:
    unconfigured_settings = Settings(
        _env_file=None,
        GEMINI_API_KEY="",
        PINECONE_API_KEY="",
    )
    monkeypatch.setattr(main_module, "settings", unconfigured_settings)
    monkeypatch.setattr(health, "settings", unconfigured_settings)

    with TestClient(app) as client:
        response = client.get("/readiness")

    assert response.status_code == 503
    assert response.json()["status"] == "unhealthy"
    assert response.json()["dependencies"]["configuration"]["status"] == "unhealthy"


class FakeReadinessVectorStore:
    def __init__(self, *, ready: bool, vector_count: int) -> None:
        self.ready = ready
        self.vector_count = vector_count
        self.namespace_vector_count_calls = 0

    async def check_index_readiness(self) -> tuple[bool, str]:
        return self.ready, "Pinecone index is ready"

    async def namespace_vector_count(self) -> int:
        self.namespace_vector_count_calls += 1
        return self.vector_count


def _configured_settings() -> Settings:
    return Settings(
        GEMINI_API_KEY="test-gemini-key",
        PINECONE_API_KEY="test-pinecone-key",
        PINECONE_NAMESPACE="test-namespace",
    )


@pytest.mark.asyncio
async def test_readiness_rejects_empty_configured_namespace(monkeypatch) -> None:
    configured_settings = _configured_settings()
    vector_store = FakeReadinessVectorStore(ready=True, vector_count=0)
    services = SimpleNamespace(
        settings=configured_settings,
        vector_store=vector_store,
    )
    request = SimpleNamespace(
        app=SimpleNamespace(state=SimpleNamespace(services=services))
    )
    response = Response()
    monkeypatch.setattr(health, "settings", configured_settings)

    result = await health.readiness_check(request, response)  # type: ignore[arg-type]

    assert response.status_code == 503
    assert result.status == "unhealthy"
    assert result.dependencies["pinecone"].status == "unhealthy"
    assert result.dependencies["pinecone"].detail == (
        "Pinecone namespace 'test-namespace' is empty; run ingestion first"
    )


@pytest.mark.asyncio
async def test_readiness_reports_visible_namespace_count(monkeypatch) -> None:
    configured_settings = _configured_settings()
    vector_store = FakeReadinessVectorStore(ready=True, vector_count=16)
    services = SimpleNamespace(
        settings=configured_settings,
        vector_store=vector_store,
    )
    request = SimpleNamespace(
        app=SimpleNamespace(state=SimpleNamespace(services=services))
    )
    response = Response()
    monkeypatch.setattr(health, "settings", configured_settings)

    result = await health.readiness_check(request, response)  # type: ignore[arg-type]

    assert response.status_code == 200
    assert result.status == "healthy"
    assert result.dependencies["pinecone"].status == "healthy"
    assert result.dependencies["pinecone"].detail == (
        "Pinecone index is ready; namespace 'test-namespace' contains 16 vectors"
    )


@pytest.mark.asyncio
async def test_readiness_does_not_count_namespace_when_index_is_unready(
    monkeypatch,
) -> None:
    configured_settings = _configured_settings()
    vector_store = FakeReadinessVectorStore(ready=False, vector_count=16)
    services = SimpleNamespace(
        settings=configured_settings,
        vector_store=vector_store,
    )
    request = SimpleNamespace(
        app=SimpleNamespace(state=SimpleNamespace(services=services))
    )
    response = Response()
    monkeypatch.setattr(health, "settings", configured_settings)

    result = await health.readiness_check(request, response)  # type: ignore[arg-type]

    assert response.status_code == 503
    assert result.status == "unhealthy"
    assert vector_store.namespace_vector_count_calls == 0
