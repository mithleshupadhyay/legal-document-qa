from pydantic import Field

from legal_document_qa.shared.schemas.common import APIModel


class RetrievedChunk(APIModel):
    chunk_id: str = Field(..., min_length=1)
    document_id: str = Field(..., min_length=1)
    source_path: str = Field(..., min_length=1)
    source_file: str = Field(..., min_length=1)
    document_title: str = Field(..., min_length=1)
    section: str = Field(..., min_length=1)
    chunk_index: int = Field(..., ge=0)
    text: str = Field(..., min_length=1)
    content_sha256: str = Field(..., min_length=64, max_length=64)
    score: float = Field(..., ge=-1.0, le=1.0)


class ContextGrade(APIModel):
    answerable: bool
    supporting_chunk_ids: list[str] = Field(default_factory=list, max_length=10)
    reason: str = Field(..., min_length=1, max_length=500)


class GeneratedAnswer(APIModel):
    answer: str = Field(..., min_length=1, max_length=4000)
    cited_chunk_ids: list[str] = Field(..., min_length=1, max_length=10)
