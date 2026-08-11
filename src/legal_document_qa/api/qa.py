import asyncio
import logging

from fastapi import APIRouter, Depends, HTTPException, status

from legal_document_qa.agent.graph import run_qa_graph
from legal_document_qa.shared.dependencies import (
    ApplicationServices,
    get_application_services,
)
from legal_document_qa.shared.schemas.query import AskRequest, AskResponse

logger = logging.getLogger(__name__)

router = APIRouter(tags=["question answering"])


@router.post(
    "/ask",
    response_model=AskResponse,
    summary="Answer a question using only indexed documents",
)
async def ask_endpoint(
    payload: AskRequest,
    services: ApplicationServices = Depends(get_application_services),
) -> AskResponse:
    logger.info(
        f"[QueryAPI] Starting question length={len(payload.question)} "
        f"include_trace={payload.include_trace}"
    )
    try:
        async with asyncio.timeout(services.settings.qa_request_timeout_seconds):
            response = await run_qa_graph(
                graph=services.qa_graph,
                question=payload.question,
                include_trace=payload.include_trace,
                recursion_limit=services.settings.graph_recursion_limit,
            )
    except TimeoutError as error:
        logger.warning(
            f"[QueryAPI] Workflow timeout error={type(error).__name__} "
            f"timeout_seconds={services.settings.qa_request_timeout_seconds}"
        )
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail="The question-answering workflow timed out.",
        ) from error
    except Exception as error:
        logger.exception(
            f"[QueryAPI] Provider request failed error={type(error).__name__}"
        )
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="A retrieval or model provider request failed.",
        ) from error

    logger.info(
        f"[QueryAPI] Completed status={response.status.value} "
        f"citations={len(response.citations)}"
    )
    return response
