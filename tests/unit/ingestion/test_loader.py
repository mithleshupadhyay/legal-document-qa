from pathlib import Path

import pytest

from legal_document_qa.ingestion.loader import (
    load_documents,
    normalize_document_text,
)


def test_load_documents_reads_supported_files_recursively_and_skips_manifests(
    tmp_path: Path,
) -> None:
    nested_path = tmp_path / "nested"
    nested_path.mkdir()
    (tmp_path / "README.txt").write_text("Corpus manifest", encoding="utf-8")
    (tmp_path / "ignored.json").write_text('{"ignored": true}', encoding="utf-8")
    (tmp_path / "b_notes.txt").write_text(
        "First\u00a0line\r\n\r\nSecond\tline\r\n",
        encoding="utf-8",
    )
    (nested_path / "a_matter.md").write_text(
        "# Matter\u2009Title\r\n\r\n## Summary\r\nFacts.\r\n",
        encoding="utf-8",
    )

    documents = load_documents(tmp_path)

    assert [document.source_path for document in documents] == [
        "b_notes.txt",
        "nested/a_matter.md",
    ]
    assert documents[0].source_file == "b_notes.txt"
    assert documents[0].document_title == "b notes"
    assert documents[0].text == "First line\n\nSecond line"
    assert documents[1].document_title == "Matter Title"
    assert documents[1].text == "# Matter Title\n\n## Summary\nFacts."


def test_load_documents_skips_empty_supported_files(tmp_path: Path) -> None:
    (tmp_path / "empty.md").write_text("\r\n\u00a0\t\r\n", encoding="utf-8")
    (tmp_path / "matter.txt").write_text("Matter facts", encoding="utf-8")

    documents = load_documents(tmp_path)

    assert [document.source_file for document in documents] == ["matter.txt"]


def test_load_documents_rejects_invalid_corpus_path(tmp_path: Path) -> None:
    missing_path = tmp_path / "missing"
    file_path = tmp_path / "corpus.txt"
    file_path.write_text("content", encoding="utf-8")

    with pytest.raises(FileNotFoundError, match="Corpus path does not exist"):
        load_documents(missing_path)

    with pytest.raises(NotADirectoryError, match="Corpus path is not a directory"):
        load_documents(file_path)


def test_normalize_document_text_is_stable_across_line_endings_and_spaces() -> None:
    crlf_text = "\ufeffAlpha\u00a0 beta\r\n\r\n\r\nGamma\t delta\r\n"
    lf_text = "Alpha beta\n\nGamma delta\n"

    assert normalize_document_text(crlf_text) == normalize_document_text(lf_text)
