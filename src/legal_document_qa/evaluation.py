import argparse
import asyncio
import json
import logging
import math
import re
import unicodedata
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, Self
from urllib.parse import urlsplit, urlunsplit

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from legal_document_qa.shared.schemas.query import AskResponse

logger = logging.getLogger(__name__)

DEFAULT_API_URL = "http://127.0.0.1:8000"
DEFAULT_CASES_PATH = Path("eval/test_cases.json")
DEFAULT_OUTPUT_PATH = Path("eval/results.json")
DEFAULT_TIMEOUT_SECONDS = 120.0
DEFAULT_REQUEST_INTERVAL_SECONDS = 0.0

CaseType = Literal["in_corpus", "out_of_corpus"]
ResultStatus = Literal["pass", "fail"]

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "being",
        "by",
        "did",
        "do",
        "does",
        "for",
        "had",
        "has",
        "have",
        "he",
        "her",
        "hers",
        "him",
        "his",
        "i",
        "if",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "our",
        "ours",
        "she",
        "s",
        "that",
        "the",
        "their",
        "theirs",
        "them",
        "these",
        "they",
        "this",
        "those",
        "to",
        "us",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "whom",
        "whose",
        "with",
        "you",
        "your",
        "yours",
    }
)
_CRITICAL_FACT_TOKENS = frozenset(
    {
        "above",
        "after",
        "before",
        "both",
        "from",
        "may",
        "must",
        "no",
        "not",
        "unless",
        "until",
        "without",
    }
)
_DIAGNOSTIC_TOKEN_ALIASES = {
    "permit": "may",
    "permits": "may",
    "permitted": "may",
}
_TOKEN_PATTERN = re.compile(r"[^\W_]+", flags=re.UNICODE)
_REQUIRED_CITATION_STRINGS = (
    "chunk_id",
    "source_path",
    "source_file",
    "document_title",
    "section",
    "text",
)


class EvaluationModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class EvaluationCase(EvaluationModel):
    id: str | int
    type: CaseType
    question: str = Field(..., min_length=3, max_length=2000)
    expected_facts: list[str] = Field(default_factory=list)
    expected_source_files: list[str] = Field(default_factory=list)
    status: str | None = None
    notes: str | None = None

    @model_validator(mode="after")
    def validate_expectations(self) -> Self:
        if not str(self.id).strip():
            raise ValueError("case id cannot be empty")
        if any(not fact.strip() for fact in self.expected_facts):
            raise ValueError("expected facts cannot contain empty values")
        if any(not source.strip() for source in self.expected_source_files):
            raise ValueError("expected source files cannot contain empty values")
        if self.type == "in_corpus" and not self.expected_source_files:
            raise ValueError("in-corpus cases require at least one expected source")
        if self.type == "out_of_corpus" and self.expected_source_files:
            raise ValueError("out-of-corpus cases must not expect source files")
        return self


class EvaluationChecks(EvaluationModel):
    http_200: bool = False
    response_schema: bool = False
    citation_structure: bool = False
    answer_status: bool = False
    source_files: bool = False
    expected_facts: bool | None = None
    empty_out_of_corpus_citations: bool | None = None


class CaseEvaluationResult(EvaluationModel):
    id: str | int
    type: CaseType
    question: str
    result: ResultStatus
    http_status_code: int | None
    api_status: str | None
    answer: str | None
    expected_source_files: list[str]
    cited_source_files: list[str]
    matched_expected_facts: list[str]
    missing_expected_facts: list[str]
    checks: EvaluationChecks
    notes: list[str]


class EvaluationSummary(EvaluationModel):
    total: int
    passed: int
    failed: int


class EvaluationReport(EvaluationModel):
    schema_version: int = 1
    generated_at_utc: str
    api_url: str
    cases_file: str
    overall_result: ResultStatus
    summary: EvaluationSummary
    results: list[CaseEvaluationResult]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate the running legal-document Q&A HTTP API.",
    )
    parser.add_argument(
        "--api-url",
        default=DEFAULT_API_URL,
        help=f"API base URL (default: {DEFAULT_API_URL}).",
    )
    parser.add_argument(
        "--cases",
        type=Path,
        default=DEFAULT_CASES_PATH,
        help=f"Evaluation case JSON file (default: {DEFAULT_CASES_PATH}).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help=f"Result JSON file (default: {DEFAULT_OUTPUT_PATH}).",
    )
    parser.add_argument(
        "--timeout",
        type=_positive_timeout,
        default=DEFAULT_TIMEOUT_SECONDS,
        help=(
            f"Per-request timeout in seconds (default: {DEFAULT_TIMEOUT_SECONDS:g})."
        ),
    )
    parser.add_argument(
        "--request-interval",
        type=float,
        default=DEFAULT_REQUEST_INTERVAL_SECONDS,
        help=(
            "Minimum pause between API requests in seconds "
            f"(default: {DEFAULT_REQUEST_INTERVAL_SECONDS:g})."
        ),
    )
    return parser


def load_cases(cases_path: Path) -> list[EvaluationCase]:
    try:
        raw_cases: object = json.loads(cases_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError("Evaluation cases must contain valid JSON") from error

    if not isinstance(raw_cases, list) or not raw_cases:
        raise ValueError("Evaluation cases must be a non-empty JSON array")

    cases: list[EvaluationCase] = []
    seen_ids: set[str] = set()
    for case_index, raw_case in enumerate(raw_cases):
        try:
            case = EvaluationCase.model_validate(raw_case)
        except ValidationError as error:
            raise ValueError(
                f"Evaluation case at index {case_index} is invalid"
            ) from error
        normalized_id = str(case.id)
        if normalized_id in seen_ids:
            raise ValueError(f"Evaluation case id is duplicated: {normalized_id}")
        seen_ids.add(normalized_id)
        cases.append(case)
    return cases


async def evaluate_cases(
    *,
    cases: Sequence[EvaluationCase],
    api_url: str,
    timeout: float,
    request_interval: float = DEFAULT_REQUEST_INTERVAL_SECONDS,
    transport: httpx.AsyncBaseTransport | None = None,
) -> list[CaseEvaluationResult]:
    normalized_api_url = normalize_api_url(api_url)
    ask_url = f"{normalized_api_url}/ask"
    async with httpx.AsyncClient(
        timeout=httpx.Timeout(timeout),
        transport=transport,
    ) as client:
        results: list[CaseEvaluationResult] = []
        for case_index, case in enumerate(cases):
            if case_index > 0 and request_interval > 0:
                await asyncio.sleep(request_interval)
            results.append(
                await _evaluate_case(
                    case=case,
                    client=client,
                    ask_url=ask_url,
                )
            )
    return results


async def run_evaluation(
    *,
    api_url: str,
    cases_path: Path,
    output_path: Path,
    timeout: float,
    request_interval: float = DEFAULT_REQUEST_INTERVAL_SECONDS,
    transport: httpx.AsyncBaseTransport | None = None,
) -> EvaluationReport:
    if cases_path.resolve() == output_path.resolve():
        raise ValueError("The output path must differ from the cases path")
    if timeout <= 0 or not math.isfinite(timeout):
        raise ValueError("Timeout must be a finite number greater than zero")
    if request_interval < 0 or not math.isfinite(request_interval):
        raise ValueError("Request interval must be a finite non-negative number")

    normalized_api_url = normalize_api_url(api_url)
    cases = load_cases(cases_path)
    results = await evaluate_cases(
        cases=cases,
        api_url=normalized_api_url,
        timeout=timeout,
        request_interval=request_interval,
        transport=transport,
    )
    passed = sum(result.result == "pass" for result in results)
    failed = len(results) - passed
    report = EvaluationReport(
        generated_at_utc=datetime.now(UTC)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z"),
        api_url=normalized_api_url,
        cases_file=cases_path.name,
        overall_result="pass" if failed == 0 else "fail",
        summary=EvaluationSummary(
            total=len(results),
            passed=passed,
            failed=failed,
        ),
        results=results,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    serialized_report = json.dumps(
        report.model_dump(mode="json"),
        ensure_ascii=False,
        indent=2,
    )
    output_path.write_text(serialized_report + "\n", encoding="utf-8")
    return report


def normalize_api_url(api_url: str) -> str:
    raw_url = api_url.strip().rstrip("/")
    parsed_url = urlsplit(raw_url)
    if parsed_url.scheme not in {"http", "https"} or not parsed_url.hostname:
        raise ValueError("API URL must be an absolute HTTP or HTTPS URL")
    if parsed_url.query or parsed_url.fragment:
        raise ValueError("API URL must not contain a query string or fragment")

    try:
        port = parsed_url.port
    except ValueError as error:
        raise ValueError("API URL contains an invalid port") from error

    hostname = parsed_url.hostname
    if ":" in hostname and not hostname.startswith("["):
        hostname = f"[{hostname}]"
    netloc = hostname if port is None else f"{hostname}:{port}"
    path = parsed_url.path.rstrip("/")
    return urlunsplit((parsed_url.scheme, netloc, path, "", ""))


def diagnostic_fact_match(*, expected_fact: str, answer: str) -> bool:
    expected_tokens = _diagnostic_tokens(expected_fact)
    answer_tokens = set(_diagnostic_tokens(answer))
    if not expected_tokens:
        return _normalized_text(expected_fact) in _normalized_text(answer)

    expected_token_set = set(expected_tokens)
    required_exact_tokens = {
        token
        for token in expected_token_set
        if token.isdigit() or token in _CRITICAL_FACT_TOKENS
    }
    if not required_exact_tokens.issubset(answer_tokens):
        return False

    matched_count = len(expected_token_set & answer_tokens)
    required_count = (
        len(expected_token_set)
        if len(expected_token_set) <= 3
        else math.ceil(len(expected_token_set) * 0.75)
    )
    return matched_count >= required_count


async def _evaluate_case(
    *,
    case: EvaluationCase,
    client: httpx.AsyncClient,
    ask_url: str,
) -> CaseEvaluationResult:
    checks = EvaluationChecks(
        expected_facts=False if case.type == "in_corpus" else None,
        empty_out_of_corpus_citations=(False if case.type == "out_of_corpus" else None),
    )
    notes: list[str] = []
    http_status_code: int | None = None
    api_status: str | None = None
    answer: str | None = None
    cited_source_files: list[str] = []
    matched_expected_facts: list[str] = []
    missing_expected_facts = (
        list(case.expected_facts) if case.type == "in_corpus" else []
    )

    try:
        response = await client.post(
            ask_url,
            json={"question": case.question, "include_trace": False},
        )
    except httpx.RequestError as error:
        notes.append(f"HTTP request failed ({type(error).__name__}).")
        return _case_result(
            case=case,
            checks=checks,
            notes=notes,
            http_status_code=http_status_code,
            api_status=api_status,
            answer=answer,
            cited_source_files=cited_source_files,
            matched_expected_facts=matched_expected_facts,
            missing_expected_facts=missing_expected_facts,
        )

    http_status_code = response.status_code
    checks.http_200 = response.status_code == 200
    if not checks.http_200:
        notes.append(f"Expected HTTP 200, received HTTP {response.status_code}.")
        return _case_result(
            case=case,
            checks=checks,
            notes=notes,
            http_status_code=http_status_code,
            api_status=api_status,
            answer=answer,
            cited_source_files=cited_source_files,
            matched_expected_facts=matched_expected_facts,
            missing_expected_facts=missing_expected_facts,
        )

    try:
        raw_payload: object = response.json()
    except ValueError:
        notes.append("HTTP 200 response was not valid JSON.")
        return _case_result(
            case=case,
            checks=checks,
            notes=notes,
            http_status_code=http_status_code,
            api_status=api_status,
            answer=answer,
            cited_source_files=cited_source_files,
            matched_expected_facts=matched_expected_facts,
            missing_expected_facts=missing_expected_facts,
        )

    citation_errors = _citation_structure_errors(raw_payload)
    checks.citation_structure = not citation_errors
    notes.extend(citation_errors)
    raw_answer = raw_payload.get("answer") if isinstance(raw_payload, Mapping) else None
    answer = (
        _sanitize_text(raw_answer, limit=4000)
        if isinstance(raw_answer, str) and raw_answer.strip()
        else None
    )
    cited_source_files = _cited_source_files(raw_payload)

    try:
        parsed_response = AskResponse.model_validate(raw_payload)
    except ValidationError as error:
        notes.append(
            f"Response schema validation failed ({error.error_count()} errors)."
        )
        return _case_result(
            case=case,
            checks=checks,
            notes=notes,
            http_status_code=http_status_code,
            api_status=api_status,
            answer=answer,
            cited_source_files=cited_source_files,
            matched_expected_facts=matched_expected_facts,
            missing_expected_facts=missing_expected_facts,
        )

    checks.response_schema = True
    api_status = parsed_response.status.value
    answer = _sanitize_text(parsed_response.answer, limit=4000)

    expected_status = "answered" if case.type == "in_corpus" else "not_found"
    checks.answer_status = api_status == expected_status
    if not checks.answer_status:
        notes.append(
            f"Expected API status '{expected_status}', received '{api_status}'."
        )

    expected_sources = {
        _canonical_source_file(source) for source in case.expected_source_files
    }
    actual_sources = {
        _canonical_source_file(citation.source_file)
        for citation in parsed_response.citations
    }
    cited_source_files = sorted(actual_sources)
    checks.source_files = actual_sources == expected_sources
    if not checks.source_files:
        missing_sources = sorted(expected_sources - actual_sources)
        unexpected_sources = sorted(actual_sources - expected_sources)
        if missing_sources:
            notes.append(
                "Missing expected citation source files: "
                + ", ".join(missing_sources)
                + "."
            )
        if unexpected_sources:
            notes.append(
                "Unexpected citation source files: "
                + ", ".join(unexpected_sources)
                + "."
            )

    if case.type == "in_corpus":
        matched_expected_facts = [
            fact
            for fact in case.expected_facts
            if diagnostic_fact_match(expected_fact=fact, answer=parsed_response.answer)
        ]
        missing_expected_facts = [
            fact for fact in case.expected_facts if fact not in matched_expected_facts
        ]
        checks.expected_facts = not missing_expected_facts
        if missing_expected_facts:
            notes.append(
                "Expected-fact diagnostic did not match: "
                + "; ".join(missing_expected_facts)
                + "."
            )
    else:
        checks.empty_out_of_corpus_citations = not parsed_response.citations
        if not checks.empty_out_of_corpus_citations:
            notes.append("Out-of-corpus response returned one or more citations.")

    return _case_result(
        case=case,
        checks=checks,
        notes=notes,
        http_status_code=http_status_code,
        api_status=api_status,
        answer=answer,
        cited_source_files=cited_source_files,
        matched_expected_facts=matched_expected_facts,
        missing_expected_facts=missing_expected_facts,
    )


def _case_result(
    *,
    case: EvaluationCase,
    checks: EvaluationChecks,
    notes: list[str],
    http_status_code: int | None,
    api_status: str | None,
    answer: str | None,
    cited_source_files: list[str],
    matched_expected_facts: list[str],
    missing_expected_facts: list[str],
) -> CaseEvaluationResult:
    required_checks = [
        checks.http_200,
        checks.response_schema,
        checks.citation_structure,
        checks.answer_status,
        checks.source_files,
    ]
    if checks.expected_facts is not None:
        required_checks.append(checks.expected_facts)
    if checks.empty_out_of_corpus_citations is not None:
        required_checks.append(checks.empty_out_of_corpus_citations)
    passed = all(required_checks)
    result_notes = list(notes)
    if passed and not result_notes:
        result_notes.append("All checks passed.")

    return CaseEvaluationResult(
        id=case.id,
        type=case.type,
        question=case.question,
        result="pass" if passed else "fail",
        http_status_code=http_status_code,
        api_status=api_status,
        answer=answer,
        expected_source_files=sorted(
            {_canonical_source_file(source) for source in case.expected_source_files}
        ),
        cited_source_files=cited_source_files,
        matched_expected_facts=matched_expected_facts,
        missing_expected_facts=missing_expected_facts,
        checks=checks,
        notes=result_notes,
    )


def _citation_structure_errors(raw_payload: object) -> list[str]:
    if not isinstance(raw_payload, Mapping):
        return ["Response JSON must be an object."]
    raw_citations = raw_payload.get("citations")
    if not isinstance(raw_citations, list):
        return ["Response citations must be a list."]

    errors: list[str] = []
    seen_chunk_ids: set[str] = set()
    for citation_index, raw_citation in enumerate(raw_citations):
        prefix = f"Citation {citation_index}"
        if not isinstance(raw_citation, Mapping):
            errors.append(f"{prefix} must be an object.")
            continue

        for field_name in _REQUIRED_CITATION_STRINGS:
            field_value = raw_citation.get(field_name)
            if not isinstance(field_value, str) or not field_value.strip():
                errors.append(f"{prefix} field '{field_name}' must be non-empty text.")

        chunk_id = raw_citation.get("chunk_id")
        if isinstance(chunk_id, str) and chunk_id.strip():
            if chunk_id in seen_chunk_ids:
                errors.append(f"{prefix} repeats chunk_id '{chunk_id}'.")
            seen_chunk_ids.add(chunk_id)

        chunk_index = raw_citation.get("chunk_index")
        if (
            not isinstance(chunk_index, int)
            or isinstance(chunk_index, bool)
            or chunk_index < 0
        ):
            errors.append(
                f"{prefix} field 'chunk_index' must be a non-negative integer."
            )

        score = raw_citation.get("score")
        if (
            not isinstance(score, (int, float))
            or isinstance(score, bool)
            or not math.isfinite(float(score))
            or not -1.0 <= float(score) <= 1.0
        ):
            errors.append(
                f"{prefix} field 'score' must be a finite number from -1 to 1."
            )
    return errors


def _cited_source_files(raw_payload: object) -> list[str]:
    if not isinstance(raw_payload, Mapping):
        return []
    raw_citations = raw_payload.get("citations")
    if not isinstance(raw_citations, list):
        return []

    source_files: set[str] = set()
    for raw_citation in raw_citations:
        if not isinstance(raw_citation, Mapping):
            continue
        source_file = raw_citation.get("source_file")
        if isinstance(source_file, str) and source_file.strip():
            source_files.add(_canonical_source_file(source_file))
    return sorted(source_files)


def _sanitize_text(value: str, *, limit: int) -> str:
    without_control_characters = "".join(
        character
        for character in value
        if character in {"\n", "\t"}
        or not unicodedata.category(character).startswith("C")
    )
    return without_control_characters.strip()[:limit]


def _canonical_source_file(value: str) -> str:
    normalized = value.strip().replace("\\", "/")
    return _sanitize_text(normalized.rsplit("/", maxsplit=1)[-1], limit=255)


def _diagnostic_tokens(value: str) -> list[str]:
    normalized = _normalized_text(value)
    return [
        _DIAGNOSTIC_TOKEN_ALIASES.get(token, token)
        for token in _TOKEN_PATTERN.findall(normalized)
        if token not in _STOPWORDS
    ]


def _normalized_text(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value).casefold()
    normalized = re.sub(r"\ba\s*\.\s*m\s*\.?", " am ", normalized)
    normalized = re.sub(r"\bp\s*\.\s*m\s*\.?", " pm ", normalized)
    normalized = re.sub(r"(?<=\w)[’']s\b", "", normalized)
    normalized = re.sub(r"(?<=\d)[,\u066c\u202f](?=\d)", "", normalized)
    return " ".join(_TOKEN_PATTERN.findall(normalized))


def _positive_timeout(value: str) -> float:
    try:
        parsed_value = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("timeout must be a number") from error
    if parsed_value <= 0 or not math.isfinite(parsed_value):
        raise argparse.ArgumentTypeError("timeout must be greater than zero")
    return parsed_value


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    arguments = parser.parse_args(argv)
    logging.basicConfig(format="%(levelname)s: %(message)s", level=logging.INFO)

    try:
        report = asyncio.run(
            run_evaluation(
                api_url=arguments.api_url,
                cases_path=arguments.cases,
                output_path=arguments.output,
                timeout=arguments.timeout,
                request_interval=arguments.request_interval,
            )
        )
    except (OSError, ValueError) as error:
        logger.error(f"[Evaluation] Could not run: {type(error).__name__}: {error}")
        return 2

    logger.info(
        f"[Evaluation] Completed total={report.summary.total} "
        f"passed={report.summary.passed} failed={report.summary.failed} "
        f"output={arguments.output}"
    )
    return 0 if report.summary.failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
