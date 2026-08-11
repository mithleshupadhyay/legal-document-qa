import asyncio
from types import SimpleNamespace
from typing import Any

from fastapi.testclient import TestClient

from legal_document_qa import main as main_module
from legal_document_qa.main import app
from legal_document_qa.shared.config import Settings
from legal_document_qa.shared.dependencies import get_application_services
from legal_document_qa.shared.schemas.query import AnswerStatus, Citation, TraceStep


class FakeGraph:
    async def ainvoke(
        self,
        graph_state: dict[str, Any],
        config: dict[str, Any],
    ) -> dict[str, Any]:
        assert config == {"recursion_limit": 8}
        return {
            **graph_state,
            "answer": "Either party must give 60 days written notice.",
            "answer_status": AnswerStatus.ANSWERED,
            "citations": [
                Citation(
                    chunk_id="chunk-1",
                    source_path="corpus/02_employment_agreement_excerpt.md",
                    source_file="02_employment_agreement_excerpt.md",
                    document_title="Employment agreement excerpt",
                    section="Notice period",
                    chunk_index=0,
                    score=0.91,
                    text="Either party may end this agreement by giving 60 days notice.",
                )
            ],
            "trace": [TraceStep(node="retrieve", detail="Retrieved 1 chunk")],
        }


class FailingGraph:
    async def ainvoke(
        self,
        graph_state: dict[str, Any],
        config: dict[str, Any],
    ) -> dict[str, Any]:
        raise RuntimeError("provider failed")


class SlowGraph:
    def __init__(self) -> None:
        self.cancelled = False

    async def ainvoke(
        self,
        graph_state: dict[str, Any],
        config: dict[str, Any],
    ) -> dict[str, Any]:
        del graph_state, config
        try:
            await asyncio.sleep(1)
        except asyncio.CancelledError:
            self.cancelled = True
            raise
        raise AssertionError("The workflow timeout should cancel the graph")


def _services(
    *,
    graph: object,
    timeout_seconds: float = 90.0,
) -> SimpleNamespace:
    return SimpleNamespace(
        qa_graph=graph,
        settings=Settings(
            APP_ENV="test",
            GEMINI_API_KEY="test-gemini-key",
            PINECONE_API_KEY="test-pinecone-key",
            QA_REQUEST_TIMEOUT_SECONDS=timeout_seconds,
        ),
    )


def test_ask_returns_grounded_response_and_request_id() -> None:
    app.dependency_overrides[get_application_services] = lambda: _services(
        graph=FakeGraph()
    )
    try:
        with TestClient(app) as client:
            response = client.post(
                "/ask",
                headers={"X-Request-ID": "request-123"},
                json={
                    "question": "What notice period applies?",
                    "include_trace": True,
                },
            )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    assert response.headers["X-Request-ID"] == "request-123"
    assert response.json() == {
        "answer": "Either party must give 60 days written notice.",
        "status": "answered",
        "citations": [
            {
                "chunk_id": "chunk-1",
                "source_path": "corpus/02_employment_agreement_excerpt.md",
                "source_file": "02_employment_agreement_excerpt.md",
                "document_title": "Employment agreement excerpt",
                "section": "Notice period",
                "chunk_index": 0,
                "score": 0.91,
                "text": "Either party may end this agreement by giving 60 days notice.",
            }
        ],
        "trace": [{"node": "retrieve", "detail": "Retrieved 1 chunk"}],
    }


def test_ask_rejects_whitespace_question() -> None:
    app.dependency_overrides[get_application_services] = lambda: _services(
        graph=FakeGraph()
    )
    try:
        with TestClient(app) as client:
            response = client.post("/ask", json={"question": "   "})
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 422


def test_ask_returns_503_when_provider_configuration_is_missing(monkeypatch) -> None:
    monkeypatch.setattr(
        main_module,
        "settings",
        Settings(
            _env_file=None,
            GEMINI_API_KEY="",
            PINECONE_API_KEY="",
        ),
    )

    with TestClient(app) as client:
        response = client.post("/ask", json={"question": "Who are the parties?"})

    assert response.status_code == 503
    assert "not ready" in response.json()["detail"].lower()


def test_ask_maps_provider_failure_to_502() -> None:
    app.dependency_overrides[get_application_services] = lambda: _services(
        graph=FailingGraph()
    )
    try:
        with TestClient(app) as client:
            response = client.post(
                "/ask",
                json={"question": "Who are the parties?"},
            )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 502
    assert response.json()["detail"] == "A retrieval or model provider request failed."


def test_ask_cancels_slow_graph_and_returns_safe_504() -> None:
    graph = SlowGraph()
    app.dependency_overrides[get_application_services] = lambda: _services(
        graph=graph,
        timeout_seconds=0.01,
    )
    try:
        with TestClient(app) as client:
            response = client.post(
                "/ask",
                json={"question": "Who are the parties?"},
            )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 504
    assert response.json()["detail"] == ("The question-answering workflow timed out.")
    assert graph.cancelled is True
