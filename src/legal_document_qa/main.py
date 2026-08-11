import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any
from uuid import uuid4

from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.openapi.utils import get_openapi

from legal_document_qa.api import health, qa
from legal_document_qa.shared.config import settings
from legal_document_qa.shared.dependencies import (
    ApplicationServices,
    create_application_services,
)

load_dotenv()

logging.basicConfig(
    level=getattr(logging, settings.logging_level.upper(), logging.INFO),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    services: ApplicationServices | None = None
    configuration_errors = settings.runtime_configuration_errors()
    if configuration_errors:
        logger.warning(
            "[Startup] Provider configuration is incomplete; health endpoints "
            "remain available"
        )
    else:
        services = create_application_services(settings=settings)
    app.state.services = services

    try:
        yield
    finally:
        if services is not None:
            await services.close()


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description=(
        "Grounded Q&A over a fictional legal-document corpus using LangGraph "
        "and Pinecone."
    ),
    lifespan=lifespan,
)


@app.middleware("http")
async def request_id_middleware(request: Request, call_next):
    request_id = request.headers.get("X-Request-ID") or str(uuid4())
    request.state.request_id = request_id
    started_at = time.perf_counter()
    logger.info(
        f"[Request] Started request_id={request_id} "
        f"method={request.method} path={request.url.path}"
    )
    response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    duration_ms = max(0, int((time.perf_counter() - started_at) * 1000))
    logger.info(
        f"[Request] Completed request_id={request_id} "
        f"method={request.method} path={request.url.path} "
        f"status_code={response.status_code} duration_ms={duration_ms}"
    )
    return response


app.include_router(health.router)
app.include_router(qa.router)


def custom_openapi() -> dict[str, Any]:
    if app.openapi_schema:
        return app.openapi_schema

    app.openapi_schema = get_openapi(
        title=app.title,
        version=app.version,
        description=app.description,
        routes=app.routes,
    )
    return app.openapi_schema


app.openapi = custom_openapi  # type: ignore[method-assign]
