from collections.abc import Sequence

import pytest
from langgraph.errors import GraphRecursionError
from langgraph.graph.state import CompiledStateGraph

from legal_document_qa.agent.graph import (
    SAFE_FALLBACK_ANSWER,
    QAGraphDependencies,
    build_qa_graph,
    run_qa_graph,
)
from legal_document_qa.shared.config import Settings
from legal_document_qa.shared.schemas.query import AnswerStatus
from legal_document_qa.shared.schemas.retrieval import (
    ContextGrade,
    GeneratedAnswer,
    RetrievedChunk,
)


QUESTION = "What notice period applies under the employment agreement?"
PENALTY_QUESTION = "What penalty applies if Priya breaches the non-compete?"


class FakeQueryEmbedder:
    def __init__(self, events: list[str]) -> None:
        self.events = events
        self.questions: list[str] = []

    async def embed_query(self, *, text: str) -> list[float]:
        self.events.append("embed")
        self.questions.append(text)
        return [0.1, 0.2, 0.3]


class FakeVectorRetriever:
    def __init__(
        self,
        *,
        events: list[str],
        chunks: Sequence[RetrievedChunk],
    ) -> None:
        self.events = events
        self.chunks = list(chunks)
        self.calls = 0
        self.top_k_values: list[int] = []

    async def search(
        self,
        *,
        query_vector: Sequence[float],
        top_k: int,
    ) -> list[RetrievedChunk]:
        self.events.append("search")
        self.calls += 1
        self.top_k_values.append(top_k)
        assert list(query_vector) == [0.1, 0.2, 0.3]
        return list(self.chunks)


class FakeGroundingModel:
    def __init__(
        self,
        *,
        events: list[str],
        grade: ContextGrade | None,
        generated_answer: GeneratedAnswer | None,
        expected_question: str,
    ) -> None:
        self.events = events
        self.grade = grade
        self.generated_answer = generated_answer
        self.expected_question = expected_question
        self.grade_calls = 0
        self.generate_calls = 0
        self.graded_chunk_ids: list[list[str]] = []
        self.generated_chunk_ids: list[list[str]] = []

    async def grade_context(
        self,
        *,
        question: str,
        chunks: Sequence[RetrievedChunk],
    ) -> ContextGrade:
        self.events.append("grade")
        self.grade_calls += 1
        self.graded_chunk_ids.append([chunk.chunk_id for chunk in chunks])
        assert question == self.expected_question
        if self.grade is None:
            raise AssertionError("The context grader must not be called")
        return self.grade

    async def generate_answer(
        self,
        *,
        question: str,
        chunks: Sequence[RetrievedChunk],
    ) -> GeneratedAnswer:
        self.events.append("generate")
        self.generate_calls += 1
        self.generated_chunk_ids.append([chunk.chunk_id for chunk in chunks])
        assert question == self.expected_question
        if self.generated_answer is None:
            raise AssertionError("The answer generator must not be called")
        return self.generated_answer


class RecursionErrorGraph:
    def __init__(self) -> None:
        self.configs: list[dict[str, int]] = []

    async def ainvoke(
        self,
        graph_state: object,
        config: dict[str, int],
    ) -> None:
        del graph_state
        self.configs.append(config)
        raise GraphRecursionError("configured recursion limit reached")


@pytest.fixture
def notice_chunk() -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id="02-employment-notice-000",
        document_id="02-employment",
        source_path="02_employment_agreement_excerpt.md",
        source_file="02_employment_agreement_excerpt.md",
        document_title="Employment agreement excerpt — Bluecrest Analytics",
        section="Employment agreement excerpt / Notice period",
        chunk_index=0,
        text=("Either party may end this agreement by giving 60 days written notice."),
        content_sha256="a" * 64,
        score=0.97,
    )


def _build_graph_with_fakes(
    *,
    chunks: Sequence[RetrievedChunk],
    grade: ContextGrade | None,
    generated_answer: GeneratedAnswer | None,
    question: str = QUESTION,
) -> tuple[
    CompiledStateGraph,
    list[str],
    FakeQueryEmbedder,
    FakeVectorRetriever,
    FakeGroundingModel,
]:
    events: list[str] = []
    embedder = FakeQueryEmbedder(events)
    retriever = FakeVectorRetriever(events=events, chunks=chunks)
    grounding_model = FakeGroundingModel(
        events=events,
        grade=grade,
        generated_answer=generated_answer,
        expected_question=question,
    )
    settings = Settings(
        _env_file=None,
        RETRIEVAL_TOP_K=4,
        CONTEXT_MAX_CHUNKS=4,
    )
    graph = build_qa_graph(
        dependencies=QAGraphDependencies(
            settings=settings,
            query_embedder=embedder,
            vector_retriever=retriever,
            grounding_model=grounding_model,
        )
    )
    return graph, events, embedder, retriever, grounding_model


@pytest.mark.asyncio
async def test_sufficient_route_returns_server_derived_citations(
    notice_chunk: RetrievedChunk,
) -> None:
    graph, events, embedder, retriever, grounding_model = _build_graph_with_fakes(
        chunks=[notice_chunk],
        grade=ContextGrade(
            answerable=True,
            supporting_chunk_ids=[notice_chunk.chunk_id],
            reason="The notice clause explicitly states the period.",
        ),
        generated_answer=GeneratedAnswer(
            answer="Either party must give 60 days written notice.",
            cited_chunk_ids=[notice_chunk.chunk_id],
        ),
    )

    response = await run_qa_graph(
        graph=graph,
        question=QUESTION,
        include_trace=True,
        recursion_limit=8,
    )

    assert response.status is AnswerStatus.ANSWERED
    assert response.answer == "Either party must give 60 days written notice."
    assert len(response.citations) == 1
    assert response.citations[0].model_dump() == {
        "chunk_id": notice_chunk.chunk_id,
        "source_path": notice_chunk.source_path,
        "source_file": notice_chunk.source_file,
        "document_title": notice_chunk.document_title,
        "section": notice_chunk.section,
        "chunk_index": notice_chunk.chunk_index,
        "score": notice_chunk.score,
        "text": notice_chunk.text,
    }
    assert response.trace is not None
    assert [step.node for step in response.trace] == [
        "retrieve",
        "grade_context",
        "generate_answer",
        "validate_citations",
    ]
    assert events == ["embed", "search", "grade", "generate"]
    assert embedder.questions == [QUESTION]
    assert retriever.top_k_values == [4]
    assert grounding_model.graded_chunk_ids == [[notice_chunk.chunk_id]]
    assert grounding_model.generated_chunk_ids == [[notice_chunk.chunk_id]]


@pytest.mark.asyncio
async def test_empty_retrieval_refuses_without_grading_or_generation() -> None:
    graph, events, _, _, grounding_model = _build_graph_with_fakes(
        chunks=[],
        grade=None,
        generated_answer=None,
    )

    response = await run_qa_graph(
        graph=graph,
        question=QUESTION,
        include_trace=True,
        recursion_limit=8,
    )

    assert response.status is AnswerStatus.NOT_FOUND
    assert response.answer == SAFE_FALLBACK_ANSWER
    assert response.citations == []
    assert grounding_model.grade_calls == 0
    assert grounding_model.generate_calls == 0
    assert events == ["embed", "search"]
    assert response.trace is not None
    assert [step.node for step in response.trace] == [
        "retrieve",
        "grade_context",
        "refuse_answer",
    ]


@pytest.mark.asyncio
async def test_high_similarity_chunk_refuses_when_grader_marks_it_insufficient(
    notice_chunk: RetrievedChunk,
) -> None:
    high_similarity_chunk = notice_chunk.model_copy(update={"score": 0.999})
    graph, events, _, _, grounding_model = _build_graph_with_fakes(
        chunks=[high_similarity_chunk],
        grade=ContextGrade(
            answerable=False,
            supporting_chunk_ids=[],
            reason="The clause is relevant but does not state a breach penalty.",
        ),
        generated_answer=None,
        question=PENALTY_QUESTION,
    )

    response = await run_qa_graph(
        graph=graph,
        question=PENALTY_QUESTION,
        include_trace=True,
        recursion_limit=8,
    )

    assert response.status is AnswerStatus.NOT_FOUND
    assert response.answer == SAFE_FALLBACK_ANSWER
    assert response.citations == []
    assert grounding_model.grade_calls == 1
    assert grounding_model.generate_calls == 0
    assert events == ["embed", "search", "grade"]
    assert response.trace is not None
    assert response.trace[-1].node == "refuse_answer"


@pytest.mark.asyncio
async def test_grader_unknown_supporting_id_fails_closed(
    notice_chunk: RetrievedChunk,
) -> None:
    graph, _, _, _, grounding_model = _build_graph_with_fakes(
        chunks=[notice_chunk],
        grade=ContextGrade(
            answerable=True,
            supporting_chunk_ids=["unknown-chunk-id"],
            reason="The model incorrectly selected an unknown chunk.",
        ),
        generated_answer=None,
    )

    response = await run_qa_graph(
        graph=graph,
        question=QUESTION,
        include_trace=True,
        recursion_limit=8,
    )

    assert response.status is AnswerStatus.NOT_FOUND
    assert response.answer == SAFE_FALLBACK_ANSWER
    assert response.citations == []
    assert grounding_model.grade_calls == 1
    assert grounding_model.generate_calls == 0
    assert response.trace is not None
    assert [step.node for step in response.trace][-2:] == [
        "grade_context",
        "refuse_answer",
    ]


@pytest.mark.asyncio
async def test_generated_unknown_citation_id_fails_closed(
    notice_chunk: RetrievedChunk,
) -> None:
    graph, _, _, _, grounding_model = _build_graph_with_fakes(
        chunks=[notice_chunk],
        grade=ContextGrade(
            answerable=True,
            supporting_chunk_ids=[notice_chunk.chunk_id],
            reason="The notice clause answers the question.",
        ),
        generated_answer=GeneratedAnswer(
            answer="The notice period is 60 days.",
            cited_chunk_ids=["unknown-chunk-id"],
        ),
    )

    response = await run_qa_graph(
        graph=graph,
        question=QUESTION,
        include_trace=True,
        recursion_limit=8,
    )

    assert grounding_model.generate_calls == 1
    assert response.status is AnswerStatus.NOT_FOUND
    assert response.answer == SAFE_FALLBACK_ANSWER
    assert response.citations == []
    assert response.trace is not None
    assert [step.node for step in response.trace][-2:] == [
        "generate_answer",
        "validate_citations",
    ]
    assert response.trace[-1].detail == "Citation validation failed closed"


@pytest.mark.asyncio
async def test_generated_answer_fails_closed_when_it_omits_approved_citation(
    notice_chunk: RetrievedChunk,
) -> None:
    two_part_question = (
        "What notice period applies, and what equipment must the employee return?"
    )
    handover_chunk = notice_chunk.model_copy(
        update={
            "chunk_id": "02-employment-handover-001",
            "section": "Employment agreement excerpt / Notice period / Handover",
            "chunk_index": 1,
            "text": "During notice, the employee must hand over all laptops.",
            "content_sha256": "b" * 64,
            "score": 0.94,
        }
    )
    graph, _, _, _, grounding_model = _build_graph_with_fakes(
        chunks=[notice_chunk, handover_chunk],
        grade=ContextGrade(
            answerable=True,
            supporting_chunk_ids=[notice_chunk.chunk_id, handover_chunk.chunk_id],
            reason="Both chunks are needed to answer the two-part question.",
        ),
        generated_answer=GeneratedAnswer(
            answer="The notice period is 60 days and laptops must be returned.",
            cited_chunk_ids=[notice_chunk.chunk_id],
        ),
        question=two_part_question,
    )

    response = await run_qa_graph(
        graph=graph,
        question=two_part_question,
        include_trace=True,
        recursion_limit=8,
    )

    assert grounding_model.generated_chunk_ids == [
        [notice_chunk.chunk_id, handover_chunk.chunk_id]
    ]
    assert response.status is AnswerStatus.NOT_FOUND
    assert response.answer == SAFE_FALLBACK_ANSWER
    assert response.citations == []
    assert response.trace is not None
    assert response.trace[-1].node == "validate_citations"
    assert response.trace[-1].detail == "Citation validation failed closed"


@pytest.mark.asyncio
async def test_trace_is_none_when_not_requested(
    notice_chunk: RetrievedChunk,
) -> None:
    graph, _, _, _, _ = _build_graph_with_fakes(
        chunks=[notice_chunk],
        grade=ContextGrade(
            answerable=True,
            supporting_chunk_ids=[notice_chunk.chunk_id],
            reason="The notice clause answers the question.",
        ),
        generated_answer=GeneratedAnswer(
            answer="The notice period is 60 days.",
            cited_chunk_ids=[notice_chunk.chunk_id],
        ),
    )

    response = await run_qa_graph(
        graph=graph,
        question=QUESTION,
        include_trace=False,
        recursion_limit=8,
    )

    assert response.status is AnswerStatus.ANSWERED
    assert response.trace is None
    assert response.model_dump(mode="json")["trace"] is None


@pytest.mark.asyncio
async def test_recursion_guard_returns_safe_not_found_response() -> None:
    graph = RecursionErrorGraph()

    response = await run_qa_graph(
        graph=graph,
        question=QUESTION,
        include_trace=True,
        recursion_limit=6,
    )

    assert graph.configs == [{"recursion_limit": 6}]
    assert response.status is AnswerStatus.NOT_FOUND
    assert response.answer == SAFE_FALLBACK_ANSWER
    assert response.citations == []
    assert response.trace is not None
    assert [step.node for step in response.trace] == ["recursion_guard"]
    assert response.trace[0].detail == "Stopped at the configured limit of 6"
