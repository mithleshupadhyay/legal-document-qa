from legal_document_qa.ingestion.chunker import (
    build_chunk_id,
    build_document_id,
    chunk_document,
)
from legal_document_qa.shared.schemas.ingestion import SourceDocument


def test_markdown_chunks_retain_title_heading_and_source_offsets() -> None:
    text = (
        "# Employment Agreement\n\n"
        "Introductory terms.\n\n"
        "## Notice Period\n\n"
        "Either party must give sixty days written notice.\n\n"
        "## Confidentiality\n\n"
        "Pricing sheets are confidential."
    )
    document = SourceDocument(
        source_path="agreements/employment.md",
        source_file="employment.md",
        document_title="Employment Agreement",
        text=text,
    )

    chunks = chunk_document(document, chunk_size=200, chunk_overlap=20)

    assert [chunk.section for chunk in chunks] == [
        "Employment Agreement",
        "Employment Agreement / Notice Period",
        "Employment Agreement / Confidentiality",
    ]
    assert all(chunk.document_title == "Employment Agreement" for chunk in chunks)
    assert all(
        text[chunk.start_char : chunk.end_char] == chunk.text for chunk in chunks
    )
    assert chunks[1].text.startswith("## Notice Period")
    assert chunks[2].text.startswith("## Confidentiality")


def test_markdown_headings_inside_fenced_blocks_do_not_create_sections() -> None:
    text = (
        "# Document\n\n"
        "```markdown\n"
        "## Not a section\n"
        "```\n\n"
        "## Actual Section\n\n"
        "Actual content."
    )
    document = SourceDocument(
        source_path="document.md",
        source_file="document.md",
        document_title="Document",
        text=text,
    )

    chunks = chunk_document(document, chunk_size=200, chunk_overlap=20)

    assert [chunk.section for chunk in chunks] == [
        "Document",
        "Document / Actual Section",
    ]
    assert "## Not a section" in chunks[0].text


def test_markdown_skips_title_only_chunk_and_recognizes_strong_headings() -> None:
    text = (
        "# Fictional Statute\n\n"
        "**Section 14 — Mediation**\n\n"
        "Mediation lasts thirty days.\n\n"
        "**Section 22 — Interest**\n\n"
        "Simple interest may be awarded."
    )
    document = SourceDocument(
        source_path="statute.md",
        source_file="statute.md",
        document_title="Fictional Statute",
        text=text,
    )

    chunks = chunk_document(document, chunk_size=200, chunk_overlap=20)

    assert [chunk.section for chunk in chunks] == [
        "Fictional Statute / Section 14 — Mediation",
        "Fictional Statute / Section 22 — Interest",
    ]
    assert chunks[0].text.startswith("**Section 14 — Mediation**")
    assert chunks[1].text.startswith("**Section 22 — Interest**")


def test_long_section_prefers_natural_boundaries_and_respects_size() -> None:
    text = (
        "Alpha clause has a complete sentence. "
        "Beta clause contains several additional words for context. "
        "Gamma clause ends the fictional provision."
    )
    document = SourceDocument(
        source_path="notes.txt",
        source_file="notes.txt",
        document_title="notes",
        text=text,
    )

    chunks = chunk_document(document, chunk_size=70, chunk_overlap=15)

    assert len(chunks) >= 2
    assert all(len(chunk.text) <= 70 for chunk in chunks)
    assert chunks[0].text.endswith(".")
    assert all(
        text[chunk.start_char : chunk.end_char] == chunk.text for chunk in chunks
    )
    assert all(chunk.text[0].isalnum() for chunk in chunks)


def test_chunk_ids_ignore_absolute_root_and_raw_line_endings() -> None:
    lf_document = SourceDocument(
        source_path="nested/matter.md",
        source_file="matter.md",
        document_title="Matter",
        text="# Matter\n\nFacts",
    )
    equivalent_document = SourceDocument(
        source_path="nested\\matter.md",
        source_file="matter.md",
        document_title="Matter",
        text="# Matter\n\nFacts",
    )

    first_chunks = chunk_document(lf_document, chunk_size=200, chunk_overlap=20)
    second_chunks = chunk_document(
        equivalent_document,
        chunk_size=200,
        chunk_overlap=20,
    )

    assert first_chunks[0].document_id == second_chunks[0].document_id
    assert first_chunks[0].chunk_id == second_chunks[0].chunk_id
    assert first_chunks[0].content_sha256 == second_chunks[0].content_sha256
    assert first_chunks[0].chunk_id == build_chunk_id("nested/matter.md", 0)
    assert first_chunks[0].document_id == build_document_id("nested/matter.md")


def test_stable_chunk_id_uses_source_path_and_chunk_index_not_content() -> None:
    first_chunk_id = build_chunk_id("matter.md", 2)

    assert first_chunk_id == build_chunk_id("matter.md", 2)
    assert first_chunk_id != build_chunk_id("matter.md", 3)
    assert first_chunk_id != build_chunk_id("other/matter.md", 2)
