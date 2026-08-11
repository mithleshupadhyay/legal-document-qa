from dataclasses import dataclass

from fastapi import HTTPException, Request, status
from langgraph.graph.state import CompiledStateGraph

from legal_document_qa.agent.graph import QAGraphDependencies, build_qa_graph
from legal_document_qa.llm.gemini import GeminiGateway
from legal_document_qa.retrieval.pinecone_store import PineconeVectorStore
from legal_document_qa.shared.config import Settings


@dataclass
class ApplicationServices:
    settings: Settings
    gemini_gateway: GeminiGateway
    vector_store: PineconeVectorStore
    qa_graph: CompiledStateGraph

    async def close(self) -> None:
        try:
            await self.gemini_gateway.close()
        finally:
            await self.vector_store.close()


def create_application_services(*, settings: Settings) -> ApplicationServices:
    settings.validate_runtime_configuration()
    gemini_gateway = GeminiGateway(settings=settings)
    vector_store = PineconeVectorStore(settings=settings)
    qa_graph = build_qa_graph(
        dependencies=QAGraphDependencies(
            settings=settings,
            query_embedder=gemini_gateway,
            vector_retriever=vector_store,
            grounding_model=gemini_gateway,
        )
    )
    return ApplicationServices(
        settings=settings,
        gemini_gateway=gemini_gateway,
        vector_store=vector_store,
        qa_graph=qa_graph,
    )


def get_application_services(request: Request) -> ApplicationServices:
    services: ApplicationServices | None = getattr(
        request.app.state,
        "services",
        None,
    )
    if services is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The API is not ready. Configure provider credentials and retry.",
        )
    return services
