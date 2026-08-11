import pytest

from legal_document_qa.shared.config import Settings
from legal_document_qa.shared.dependencies import ApplicationServices


pytestmark = pytest.mark.asyncio


class RecordingCloser:
    def __init__(
        self,
        *,
        name: str,
        events: list[str],
        error: Exception | None = None,
    ) -> None:
        self.name = name
        self.events = events
        self.error = error

    async def close(self) -> None:
        self.events.append(self.name)
        if self.error is not None:
            raise self.error


async def test_services_close_vector_store_when_gemini_close_fails() -> None:
    events: list[str] = []
    services = ApplicationServices(
        settings=Settings(_env_file=None),
        gemini_gateway=RecordingCloser(  # type: ignore[arg-type]
            name="gemini",
            events=events,
            error=RuntimeError("Gemini close failed"),
        ),
        vector_store=RecordingCloser(  # type: ignore[arg-type]
            name="pinecone",
            events=events,
        ),
        qa_graph=object(),  # type: ignore[arg-type]
    )

    with pytest.raises(RuntimeError, match="Gemini close failed"):
        await services.close()

    assert events == ["gemini", "pinecone"]
