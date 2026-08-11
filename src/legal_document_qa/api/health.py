import logging
import time
from typing import Literal

from fastapi import APIRouter, Request, Response

from legal_document_qa.shared.config import settings
from legal_document_qa.shared.dependencies import ApplicationServices
from legal_document_qa.shared.schemas.common import DependencyStatus, HealthResponse

logger = logging.getLogger(__name__)

start_time = time.time()
router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    return HealthResponse(
        service=settings.app_name,
        status="healthy",
        version=settings.app_version,
        dependencies={},
    )


@router.get("/liveness")
def liveness_check() -> dict[str, float | str]:
    return {"status": "alive", "uptime_seconds": round(time.time() - start_time, 2)}


@router.get("/readiness", response_model=HealthResponse)
async def readiness_check(request: Request, response: Response) -> HealthResponse:
    dependencies: dict[str, DependencyStatus] = {}
    configuration_errors = settings.runtime_configuration_errors()
    services: ApplicationServices | None = getattr(
        request.app.state,
        "services",
        None,
    )
    response_status: Literal["healthy", "unhealthy"] = "healthy"

    if configuration_errors or services is None:
        dependencies["configuration"] = DependencyStatus(
            name="configuration",
            status="unhealthy",
            detail="Required provider configuration is incomplete",
        )
        response_status = "unhealthy"
    else:
        dependencies["configuration"] = DependencyStatus(
            name="configuration",
            status="healthy",
            detail="Required provider configuration is present",
        )
        pinecone_started_at = time.perf_counter()
        try:
            ready, detail = await services.vector_store.check_index_readiness()
            if ready:
                namespace = services.settings.pinecone_namespace
                vector_count = await services.vector_store.namespace_vector_count()
                if vector_count == 0:
                    ready = False
                    detail = (
                        f"Pinecone namespace '{namespace}' is empty; "
                        "run ingestion first"
                    )
                else:
                    detail = (
                        f"Pinecone index is ready; namespace '{namespace}' "
                        f"contains {vector_count} vectors"
                    )
            dependencies["pinecone"] = DependencyStatus(
                name="pinecone",
                status="healthy" if ready else "unhealthy",
                detail=detail,
                latency_ms=max(
                    0,
                    int((time.perf_counter() - pinecone_started_at) * 1000),
                ),
            )
            if not ready:
                response_status = "unhealthy"
        except Exception as error:
            logger.warning(
                f"[Health] Pinecone readiness failed error={type(error).__name__}"
            )
            dependencies["pinecone"] = DependencyStatus(
                name="pinecone",
                status="unhealthy",
                detail="Pinecone readiness check failed",
                latency_ms=max(
                    0,
                    int((time.perf_counter() - pinecone_started_at) * 1000),
                ),
            )
            response_status = "unhealthy"

    if response_status == "unhealthy":
        response.status_code = 503
    return HealthResponse(
        service=settings.app_name,
        status=response_status,
        version=settings.app_version,
        dependencies=dependencies,
    )
