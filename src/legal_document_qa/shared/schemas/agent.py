import operator
from enum import StrEnum
from typing import Annotated, TypedDict

from legal_document_qa.shared.schemas.query import AnswerStatus, Citation, TraceStep
from legal_document_qa.shared.schemas.retrieval import ContextGrade, RetrievedChunk


class AgentNodeName(StrEnum):
    RETRIEVE = "retrieve"
    GRADE_CONTEXT = "grade_context"
    GENERATE_ANSWER = "generate_answer"
    REFUSE_ANSWER = "refuse_answer"
    VALIDATE_CITATIONS = "validate_citations"


class AgentGraphState(TypedDict):
    question: str
    retrieved_chunks: list[RetrievedChunk]
    context_grade: ContextGrade | None
    answer: str
    answer_status: AnswerStatus
    citations: list[Citation]
    generated_citation_ids: list[str]
    trace: Annotated[list[TraceStep], operator.add]
