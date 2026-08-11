from pathlib import Path

from pydantic import Field

from legal_document_qa.shared.schemas.common import APIModel


class SourceDocument(APIModel):
    source_path: str = Field(..., min_length=1)
    source_file: str = Field(..., min_length=1)
    document_title: str = Field(..., min_length=1)
    text: str = Field(..., min_length=1)


class DocumentChunk(APIModel):
    chunk_id: str = Field(..., min_length=1)
    document_id: str = Field(..., min_length=1)
    source_path: str = Field(..., min_length=1)
    source_file: str = Field(..., min_length=1)
    document_title: str = Field(..., min_length=1)
    section: str = Field(..., min_length=1)
    chunk_index: int = Field(..., ge=0)
    start_char: int = Field(..., ge=0)
    end_char: int = Field(..., ge=0)
    text: str = Field(..., min_length=1)
    content_sha256: str = Field(..., min_length=64, max_length=64)


class IngestionResult(APIModel):
    corpus_path: Path
    namespace: str = Field(..., min_length=1)
    documents_processed: int = Field(..., ge=0)
    chunks_upserted: int = Field(..., ge=0)
    namespace_reset: bool
