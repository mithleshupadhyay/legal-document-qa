from enum import StrEnum

from pydantic import Field, field_validator

from legal_document_qa.shared.schemas.common import APIModel


class AnswerStatus(StrEnum):
    ANSWERED = "answered"
    NOT_FOUND = "not_found"


class AskRequest(APIModel):
    question: str = Field(..., min_length=3, max_length=2000)
    include_trace: bool = False

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        normalized = " ".join(value.split())
        if len(normalized) < 3:
            raise ValueError(
                "Question must contain at least 3 non-whitespace characters"
            )
        return normalized


class Citation(APIModel):
    chunk_id: str = Field(..., min_length=1)
    source_path: str = Field(..., min_length=1)
    source_file: str = Field(..., min_length=1)
    document_title: str = Field(..., min_length=1)
    section: str = Field(..., min_length=1)
    chunk_index: int = Field(..., ge=0)
    score: float = Field(..., ge=-1.0, le=1.0)
    text: str = Field(..., min_length=1)


class TraceStep(APIModel):
    node: str = Field(..., min_length=1)
    detail: str = Field(..., min_length=1, max_length=500)


class AskResponse(APIModel):
    answer: str = Field(..., min_length=1)
    status: AnswerStatus
    citations: list[Citation] = Field(default_factory=list)
    trace: list[TraceStep] | None = None
