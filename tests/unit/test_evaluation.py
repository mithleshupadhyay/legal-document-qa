import json
import re
from pathlib import Path

import httpx
import pytest

from legal_document_qa import evaluation


NOTICE_QUESTION = "What notice period applies?"
UNKNOWN_QUESTION = "Who won the matter?"
EMPLOYMENT_SOURCE = "02_employment_agreement_excerpt.md"


def _case(
    *,
    case_id: str,
    case_type: str,
    question: str,
    expected_facts: list[str],
    expected_source_files: list[str],
) -> dict[str, object]:
    return {
        "id": case_id,
        "type": case_type,
        "question": question,
        "expected_facts": expected_facts,
        "expected_source_files": expected_source_files,
        "status": "not_run",
        "notes": "Not run yet against the HTTP API.",
    }


def _citation(
    *,
    source_file: str = EMPLOYMENT_SOURCE,
    chunk_index: int | bool = 0,
) -> dict[str, object]:
    return {
        "chunk_id": f"chunk-{source_file}",
        "source_path": f"corpus/{source_file}",
        "source_file": source_file,
        "document_title": "Employment agreement excerpt",
        "section": "Notice period",
        "chunk_index": chunk_index,
        "score": 0.97,
        "text": "Either party may end the agreement with 60 days written notice.",
    }


def _write_cases(path: Path, cases: list[dict[str, object]]) -> bytes:
    path.write_text(json.dumps(cases, indent=2) + "\n", encoding="utf-8")
    return path.read_bytes()


def test_parser_defaults_to_local_http_api_and_eval_paths() -> None:
    arguments = evaluation.build_parser().parse_args([])

    assert arguments.api_url == "http://127.0.0.1:8000"
    assert arguments.cases == Path("eval/test_cases.json")
    assert arguments.output == Path("eval/results.json")
    assert arguments.timeout == 120.0
    assert arguments.request_interval == 0.0


@pytest.mark.parametrize(
    ("expected_fact", "answer", "matches"),
    [
        (
            "District Court, Riverside Bench",
            "The matter is in the DISTRICT COURT — Riverside Bench.",
            True,
        ),
        (
            "₹45,000 monthly rent",
            "Monthly rent is Rs. 45000.",
            True,
        ),
        (
            "11:00 a.m.",
            "The listing begins at 11:00 AM.",
            True,
        ),
        (
            "subletting is not allowed without written consent",
            "Subletting is allowed with written consent.",
            False,
        ),
        (
            "both parties waive in writing",
            "A party may waive the process orally.",
            False,
        ),
        (
            "may be awarded",
            "Section 22 permits simple interest to be awarded.",
            True,
        ),
    ],
)
def test_diagnostic_fact_matching_is_normalized_but_keeps_qualifiers(
    expected_fact: str,
    answer: str,
    matches: bool,
) -> None:
    assert (
        evaluation.diagnostic_fact_match(
            expected_fact=expected_fact,
            answer=answer,
        )
        is matches
    )


@pytest.mark.asyncio
async def test_run_evaluation_posts_every_question_and_writes_sanitized_results(
    monkeypatch,
    tmp_path: Path,
) -> None:
    cases_path = tmp_path / "test_cases.json"
    output_path = tmp_path / "results.json"
    original_cases = _write_cases(
        cases_path,
        [
            _case(
                case_id="in-1",
                case_type="in_corpus",
                question=NOTICE_QUESTION,
                expected_facts=["60 days written notice"],
                expected_source_files=[EMPLOYMENT_SOURCE],
            ),
            _case(
                case_id="out-1",
                case_type="out_of_corpus",
                question=UNKNOWN_QUESTION,
                expected_facts=["the winner is not stated"],
                expected_source_files=[],
            ),
        ],
    )
    requests: list[httpx.Request] = []
    sleep_calls: list[float] = []

    async def record_sleep(delay: float) -> None:
        sleep_calls.append(delay)

    monkeypatch.setattr(evaluation.asyncio, "sleep", record_sleep)

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        payload = json.loads(request.content)
        assert request.method == "POST"
        assert request.url.path == "/api/ask"
        assert payload["include_trace"] is False
        if payload["question"] == NOTICE_QUESTION:
            return httpx.Response(
                200,
                json={
                    "answer": "The agreement requires 60 days' written notice.",
                    "status": "answered",
                    "citations": [_citation()],
                    "trace": None,
                },
            )
        return httpx.Response(
            200,
            json={
                "answer": "I could not find that in the indexed documents.",
                "status": "not_found",
                "citations": [],
                "trace": None,
            },
        )

    report = await evaluation.run_evaluation(
        api_url="http://user:secret@example.test/api/",
        cases_path=cases_path,
        output_path=output_path,
        timeout=2.0,
        request_interval=0.25,
        transport=httpx.MockTransport(handler),
    )

    assert len(requests) == 2
    assert sleep_calls == [0.25]
    assert cases_path.read_bytes() == original_cases
    assert report.api_url == "http://example.test/api"
    assert report.overall_result == "pass"
    assert report.summary.model_dump() == {"total": 2, "passed": 2, "failed": 0}
    assert [result.result for result in report.results] == ["pass", "pass"]
    assert report.results[0].cited_source_files == [EMPLOYMENT_SOURCE]
    assert report.results[0].matched_expected_facts == ["60 days written notice"]
    assert report.results[1].checks.empty_out_of_corpus_citations is True
    assert report.results[1].checks.expected_facts is None
    assert re.fullmatch(
        r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z",
        report.generated_at_utc,
    )

    written_report = json.loads(output_path.read_text(encoding="utf-8"))
    assert written_report == report.model_dump(mode="json")
    assert "citations" not in written_report["results"][0]
    assert "trace" not in written_report["results"][0]
    assert "source_path" not in written_report["results"][0]
    assert "secret" not in output_path.read_text(encoding="utf-8")


@pytest.mark.asyncio
async def test_wrong_source_and_missing_fact_fail_with_diagnostics(
    tmp_path: Path,
) -> None:
    cases_path = tmp_path / "test_cases.json"
    output_path = tmp_path / "results.json"
    _write_cases(
        cases_path,
        [
            _case(
                case_id="in-1",
                case_type="in_corpus",
                question=NOTICE_QUESTION,
                expected_facts=["60 days written notice"],
                expected_source_files=[EMPLOYMENT_SOURCE],
            )
        ],
    )

    def handler(request: httpx.Request) -> httpx.Response:
        del request
        return httpx.Response(
            200,
            json={
                "answer": "The agreement contains an unspecified notice period.",
                "status": "answered",
                "citations": [_citation(source_file="unrelated.md")],
                "trace": None,
            },
        )

    report = await evaluation.run_evaluation(
        api_url="http://example.test",
        cases_path=cases_path,
        output_path=output_path,
        timeout=2.0,
        transport=httpx.MockTransport(handler),
    )

    result = report.results[0]
    assert report.summary.failed == 1
    assert result.result == "fail"
    assert result.checks.answer_status is True
    assert result.checks.citation_structure is True
    assert result.checks.source_files is False
    assert result.checks.expected_facts is False
    assert result.missing_expected_facts == ["60 days written notice"]
    assert any("Missing expected citation" in note for note in result.notes)
    assert any("Unexpected citation" in note for note in result.notes)
    assert any("Expected-fact diagnostic" in note for note in result.notes)


@pytest.mark.asyncio
async def test_structurally_invalid_citation_fails_even_if_schema_coerces_it(
    tmp_path: Path,
) -> None:
    cases_path = tmp_path / "test_cases.json"
    output_path = tmp_path / "results.json"
    _write_cases(
        cases_path,
        [
            _case(
                case_id="in-1",
                case_type="in_corpus",
                question=NOTICE_QUESTION,
                expected_facts=["60 days written notice"],
                expected_source_files=[EMPLOYMENT_SOURCE],
            )
        ],
    )

    def handler(request: httpx.Request) -> httpx.Response:
        del request
        return httpx.Response(
            200,
            json={
                "answer": "The contract requires 60 days written notice.",
                "status": "answered",
                "citations": [_citation(chunk_index=True)],
                "trace": None,
            },
        )

    report = await evaluation.run_evaluation(
        api_url="http://example.test",
        cases_path=cases_path,
        output_path=output_path,
        timeout=2.0,
        transport=httpx.MockTransport(handler),
    )

    result = report.results[0]
    assert result.result == "fail"
    assert result.checks.citation_structure is False
    assert any("chunk_index" in note for note in result.notes)


@pytest.mark.asyncio
async def test_http_failure_does_not_stop_later_questions(tmp_path: Path) -> None:
    cases_path = tmp_path / "test_cases.json"
    output_path = tmp_path / "results.json"
    _write_cases(
        cases_path,
        [
            _case(
                case_id="out-1",
                case_type="out_of_corpus",
                question="What is the Riverside population?",
                expected_facts=[],
                expected_source_files=[],
            ),
            _case(
                case_id="out-2",
                case_type="out_of_corpus",
                question=UNKNOWN_QUESTION,
                expected_facts=[],
                expected_source_files=[],
            ),
        ],
    )
    call_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        del request
        call_count += 1
        if call_count == 1:
            return httpx.Response(503, json={"detail": "not ready"})
        return httpx.Response(
            200,
            json={
                "answer": "I could not find that in the indexed documents.",
                "status": "not_found",
                "citations": [],
                "trace": None,
            },
        )

    report = await evaluation.run_evaluation(
        api_url="http://example.test",
        cases_path=cases_path,
        output_path=output_path,
        timeout=2.0,
        transport=httpx.MockTransport(handler),
    )

    assert call_count == 2
    assert report.summary.model_dump() == {"total": 2, "passed": 1, "failed": 1}
    assert report.results[0].http_status_code == 503
    assert report.results[1].result == "pass"


@pytest.mark.asyncio
async def test_runner_refuses_to_overwrite_authored_case_file(tmp_path: Path) -> None:
    cases_path = tmp_path / "test_cases.json"
    original_cases = _write_cases(
        cases_path,
        [
            _case(
                case_id="out-1",
                case_type="out_of_corpus",
                question=UNKNOWN_QUESTION,
                expected_facts=[],
                expected_source_files=[],
            )
        ],
    )

    with pytest.raises(ValueError, match="output path must differ"):
        await evaluation.run_evaluation(
            api_url="http://example.test",
            cases_path=cases_path,
            output_path=cases_path,
            timeout=2.0,
            transport=httpx.MockTransport(lambda request: httpx.Response(200)),
        )

    assert cases_path.read_bytes() == original_cases


def test_main_returns_nonzero_when_any_case_fails(monkeypatch, tmp_path: Path) -> None:
    async def fake_run_evaluation(**kwargs) -> evaluation.EvaluationReport:
        del kwargs
        return evaluation.EvaluationReport(
            generated_at_utc="2026-08-11T12:00:00Z",
            api_url="http://example.test",
            cases_file="test_cases.json",
            overall_result="fail",
            summary=evaluation.EvaluationSummary(total=1, passed=0, failed=1),
            results=[],
        )

    monkeypatch.setattr(evaluation, "run_evaluation", fake_run_evaluation)

    exit_code = evaluation.main(
        [
            "--api-url",
            "http://example.test",
            "--cases",
            str(tmp_path / "test_cases.json"),
            "--output",
            str(tmp_path / "results.json"),
        ]
    )

    assert exit_code == 1
