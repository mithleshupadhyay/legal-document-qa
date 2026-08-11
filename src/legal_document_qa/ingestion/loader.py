import logging
import re
import unicodedata
from pathlib import Path

from legal_document_qa.shared.schemas.ingestion import SourceDocument

logger = logging.getLogger(__name__)


SUPPORTED_DOCUMENT_SUFFIXES = frozenset({".md", ".txt"})


def normalize_document_text(text: str) -> str:
    """Normalize source text before chunk IDs and hashes are calculated."""

    normalized_text = unicodedata.normalize("NFC", text).lstrip("\ufeff")
    normalized_text = normalized_text.replace("\r\n", "\n").replace("\r", "\n")

    normalized_lines: list[str] = []
    previous_line_was_blank = False
    for raw_line in normalized_text.split("\n"):
        normalized_line = "".join(
            " " if character.isspace() else character for character in raw_line
        )
        normalized_line = re.sub(r" +", " ", normalized_line).strip()
        if not normalized_line:
            if normalized_lines and not previous_line_was_blank:
                normalized_lines.append("")
            previous_line_was_blank = True
            continue

        normalized_lines.append(normalized_line)
        previous_line_was_blank = False

    return "\n".join(normalized_lines).strip()


def load_documents(corpus_path: Path) -> list[SourceDocument]:
    """Load supported corpus files in deterministic relative-path order."""

    if not corpus_path.exists():
        raise FileNotFoundError(f"Corpus path does not exist: {corpus_path}")
    if not corpus_path.is_dir():
        raise NotADirectoryError(f"Corpus path is not a directory: {corpus_path}")

    source_paths = sorted(
        (
            path
            for path in corpus_path.rglob("*")
            if path.is_file()
            and path.suffix.casefold() in SUPPORTED_DOCUMENT_SUFFIXES
            and path.stem.casefold() != "readme"
        ),
        key=lambda path: path.relative_to(corpus_path).as_posix(),
    )

    documents: list[SourceDocument] = []
    for source_path in source_paths:
        relative_source_path = source_path.relative_to(corpus_path).as_posix()
        try:
            raw_text = source_path.read_text(encoding="utf-8-sig")
        except UnicodeDecodeError as error:
            raise ValueError(
                f"Document is not valid UTF-8 text: {relative_source_path}"
            ) from error

        text = normalize_document_text(raw_text)
        if not text:
            logger.warning(
                f"[IngestionLoader] Skipping empty document "
                f"source_path={relative_source_path}"
            )
            continue

        documents.append(
            SourceDocument(
                source_path=relative_source_path,
                source_file=source_path.name,
                document_title=_extract_document_title(source_path, text),
                text=text,
            )
        )

    logger.info(
        f"[IngestionLoader] Loaded documents corpus_path={corpus_path} "
        f"document_count={len(documents)}"
    )
    return documents


def _extract_document_title(source_path: Path, text: str) -> str:
    if source_path.suffix.casefold() == ".md":
        in_fenced_block = False
        for line in text.splitlines():
            stripped_line = line.lstrip()
            if stripped_line.startswith(("```", "~~~")):
                in_fenced_block = not in_fenced_block
                continue
            if in_fenced_block:
                continue

            heading_match = re.fullmatch(r"#{1}[ \t]+(.+?)\s*#*", stripped_line)
            if heading_match:
                heading = heading_match.group(1).strip()
                if heading:
                    return heading

    fallback_title = re.sub(r"[_-]+", " ", source_path.stem).strip()
    return fallback_title or source_path.name
