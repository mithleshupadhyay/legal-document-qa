import hashlib
import logging
import re
from dataclasses import dataclass
from pathlib import PurePosixPath
from uuid import NAMESPACE_URL, uuid5

from legal_document_qa.shared.schemas.ingestion import DocumentChunk, SourceDocument

logger = logging.getLogger(__name__)


ID_NAMESPACE = uuid5(NAMESPACE_URL, "legal-document-qa")
MARKDOWN_HEADING_PATTERN = re.compile(r"^(#{1,6})[ \t]+(.+?)\s*#*$")
MARKDOWN_STRONG_HEADING_PATTERN = re.compile(r"^\*\*(.+?)\*\*$")


@dataclass(frozen=True)
class _TextSegment:
    section: str
    start_char: int
    end_char: int
    text: str


def chunk_documents(
    documents: list[SourceDocument],
    *,
    chunk_size: int,
    chunk_overlap: int,
) -> list[DocumentChunk]:
    chunks: list[DocumentChunk] = []
    for document in documents:
        chunks.extend(
            chunk_document(
                document,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
        )
    return chunks


def chunk_document(
    document: SourceDocument,
    *,
    chunk_size: int,
    chunk_overlap: int,
) -> list[DocumentChunk]:
    if chunk_size < 1:
        raise ValueError("chunk_size must be greater than zero")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap cannot be negative")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    source_path = _normalize_source_path(document.source_path)
    document_id = build_document_id(source_path)
    sections = _document_sections(document)
    chunk_segments: list[_TextSegment] = []

    for section in sections:
        for segment in _split_text(
            section.text,
            base_offset=section.start_char,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        ):
            chunk_segments.append(
                _TextSegment(
                    section=section.section,
                    start_char=segment.start_char,
                    end_char=segment.end_char,
                    text=segment.text,
                )
            )

    chunks = [
        DocumentChunk(
            chunk_id=build_chunk_id(source_path, chunk_index),
            document_id=document_id,
            source_path=source_path,
            source_file=document.source_file,
            document_title=document.document_title,
            section=segment.section,
            chunk_index=chunk_index,
            start_char=segment.start_char,
            end_char=segment.end_char,
            text=segment.text,
            content_sha256=hashlib.sha256(segment.text.encode("utf-8")).hexdigest(),
        )
        for chunk_index, segment in enumerate(chunk_segments)
    ]

    logger.info(
        f"[IngestionChunker] Chunked document source_path={source_path} "
        f"chunk_count={len(chunks)}"
    )
    return chunks


def build_document_id(source_path: str) -> str:
    normalized_source_path = _normalize_source_path(source_path)
    return str(uuid5(ID_NAMESPACE, f"document:{normalized_source_path}"))


def build_chunk_id(source_path: str, chunk_index: int) -> str:
    if chunk_index < 0:
        raise ValueError("chunk_index cannot be negative")
    normalized_source_path = _normalize_source_path(source_path)
    return str(uuid5(ID_NAMESPACE, f"chunk:{normalized_source_path}:{chunk_index}"))


def _normalize_source_path(source_path: str) -> str:
    normalized_source_path = PurePosixPath(source_path.replace("\\", "/"))
    if normalized_source_path.is_absolute() or ".." in normalized_source_path.parts:
        raise ValueError("source_path must be a relative POSIX path")

    path_value = normalized_source_path.as_posix()
    if path_value in {"", "."}:
        raise ValueError("source_path must not be empty")
    return path_value


def _document_sections(document: SourceDocument) -> list[_TextSegment]:
    if not document.source_path.casefold().endswith(".md"):
        return [
            _TextSegment(
                section=document.document_title,
                start_char=0,
                end_char=len(document.text),
                text=document.text,
            )
        ]

    sections: list[_TextSegment] = []
    heading_path: list[tuple[int, str]] = []
    current_section = document.document_title
    current_start = 0
    offset = 0
    fence_marker: str | None = None

    for line in document.text.splitlines(keepends=True):
        stripped_line = line.strip()
        active_fence_marker: str | None = None
        if stripped_line.startswith("```"):
            active_fence_marker = "```"
        elif stripped_line.startswith("~~~"):
            active_fence_marker = "~~~"
        if active_fence_marker:
            if fence_marker is None:
                fence_marker = active_fence_marker
            elif active_fence_marker == fence_marker:
                fence_marker = None

        heading = _markdown_heading(stripped_line) if fence_marker is None else None
        if heading:
            if offset > current_start:
                _append_section(
                    sections,
                    section=current_section,
                    text=document.text,
                    start_char=current_start,
                    end_char=offset,
                )

            heading_level, heading_text = heading
            heading_path = [
                (level, title) for level, title in heading_path if level < heading_level
            ]
            heading_path.append((heading_level, heading_text))
            current_section = " / ".join(title for _, title in heading_path)
            current_start = offset

        offset += len(line)

    _append_section(
        sections,
        section=current_section,
        text=document.text,
        start_char=current_start,
        end_char=len(document.text),
    )

    if sections:
        return sections
    return [
        _TextSegment(
            section=document.document_title,
            start_char=0,
            end_char=len(document.text),
            text=document.text,
        )
    ]


def _markdown_heading(line: str) -> tuple[int, str] | None:
    heading_match = MARKDOWN_HEADING_PATTERN.fullmatch(line)
    if heading_match:
        return len(heading_match.group(1)), heading_match.group(2).strip()

    strong_heading_match = MARKDOWN_STRONG_HEADING_PATTERN.fullmatch(line)
    if strong_heading_match:
        return 2, strong_heading_match.group(1).strip()
    return None


def _append_section(
    sections: list[_TextSegment],
    *,
    section: str,
    text: str,
    start_char: int,
    end_char: int,
) -> None:
    raw_section = text[start_char:end_char]
    leading_whitespace = len(raw_section) - len(raw_section.lstrip())
    trailing_whitespace = len(raw_section) - len(raw_section.rstrip())
    normalized_start = start_char + leading_whitespace
    normalized_end = end_char - trailing_whitespace
    if normalized_start >= normalized_end:
        return

    section_text = text[normalized_start:normalized_end]
    non_empty_lines = [
        line.strip() for line in section_text.splitlines() if line.strip()
    ]
    if len(non_empty_lines) == 1 and _markdown_heading(non_empty_lines[0]):
        return

    sections.append(
        _TextSegment(
            section=section,
            start_char=normalized_start,
            end_char=normalized_end,
            text=section_text,
        )
    )


def _split_text(
    text: str,
    *,
    base_offset: int,
    chunk_size: int,
    chunk_overlap: int,
) -> list[_TextSegment]:
    segments: list[_TextSegment] = []
    cursor = 0

    while cursor < len(text):
        while cursor < len(text) and text[cursor].isspace():
            cursor += 1
        if cursor >= len(text):
            break

        proposed_end = min(cursor + chunk_size, len(text))
        end = (
            proposed_end
            if proposed_end == len(text)
            else _find_natural_end(text, cursor, proposed_end)
        )
        if end <= cursor:
            end = proposed_end

        raw_segment = text[cursor:end]
        leading_whitespace = len(raw_segment) - len(raw_segment.lstrip())
        trailing_whitespace = len(raw_segment) - len(raw_segment.rstrip())
        segment_start = cursor + leading_whitespace
        segment_end = end - trailing_whitespace
        if segment_start < segment_end:
            segments.append(
                _TextSegment(
                    section="",
                    start_char=base_offset + segment_start,
                    end_char=base_offset + segment_end,
                    text=text[segment_start:segment_end],
                )
            )

        if end >= len(text):
            break
        cursor = _find_next_start(
            text,
            previous_start=cursor,
            previous_end=end,
            chunk_overlap=chunk_overlap,
        )

    return segments


def _find_natural_end(text: str, start: int, proposed_end: int) -> int:
    minimum_end = start + max(1, (proposed_end - start) // 2)
    for separator in ("\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " "):
        boundary = text.rfind(separator, minimum_end, proposed_end + 1)
        if boundary < 0:
            continue
        if separator in {". ", "? ", "! ", "; ", ", "}:
            return boundary + 1
        return boundary
    return proposed_end


def _find_next_start(
    text: str,
    *,
    previous_start: int,
    previous_end: int,
    chunk_overlap: int,
) -> int:
    previous_length = previous_end - previous_start
    effective_overlap = min(chunk_overlap, max(0, previous_length // 2))
    target = max(previous_start + 1, previous_end - effective_overlap)
    if target >= previous_end:
        return previous_end

    while target < previous_end and text[target].isspace():
        target += 1
    if target >= previous_end:
        return previous_end

    if target > 0 and not text[target - 1].isspace() and not text[target].isspace():
        next_boundary = target
        while next_boundary < previous_end and not text[next_boundary].isspace():
            next_boundary += 1
        if next_boundary < previous_end:
            target = next_boundary + 1

    return min(max(target, previous_start + 1), previous_end)
