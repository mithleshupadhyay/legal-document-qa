import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from langchain_core.runnables import RunnableLambda
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from legal_document_qa.shared.config import Settings
from legal_document_qa.shared.schemas.agent import AgentGraphState, AgentNodeName
from legal_document_qa.shared.schemas.query import (
    AnswerStatus,
    AskResponse,
    Citation,
    TraceStep,
)
from legal_document_qa.shared.schemas.retrieval import (
    ContextGrade,
    GeneratedAnswer,
    RetrievedChunk,
)

logger = logging.getLogger(__name__)

SAFE_FALLBACK_ANSWER = (
    "I could not find enough information in the indexed documents to answer "
    "that question."
)


class QueryEmbedder(Protocol):
    async def embed_query(self, *, text: str) -> list[float]: ...


class VectorRetriever(Protocol):
    async def search(
        self,
        *,
        query_vector: Sequence[float],
        top_k: int,
    ) -> list[RetrievedChunk]: ...


class GroundingModel(Protocol):
    async def grade_context(
        self,
        *,
        question: str,
        chunks: Sequence[RetrievedChunk],
    ) -> ContextGrade: ...

    async def generate_answer(
        self,
        *,
        question: str,
        chunks: Sequence[RetrievedChunk],
    ) -> GeneratedAnswer: ...


@dataclass(frozen=True)
class QAGraphDependencies:
    settings: Settings
    query_embedder: QueryEmbedder
    vector_retriever: VectorRetriever
    grounding_model: GroundingModel


def build_qa_graph(
    *,
    dependencies: QAGraphDependencies,
) -> CompiledStateGraph:
    async def retrieve_node(graph_state: AgentGraphState) -> dict[str, Any]:
        logger.info("[AgentGraph] Retrieving candidate chunks")
        query_vector = await dependencies.query_embedder.embed_query(
            text=graph_state["question"]
        )
        chunks = await dependencies.vector_retriever.search(
            query_vector=query_vector,
            top_k=dependencies.settings.retrieval_top_k,
        )
        chunk_summary = ", ".join(
            f"{chunk.chunk_id}:{chunk.score:.3f}" for chunk in chunks
        )
        detail = f"Retrieved {len(chunks)} candidate chunks"
        if chunk_summary:
            detail = f"{detail}: {chunk_summary}"
        return {
            "retrieved_chunks": chunks,
            "trace": [TraceStep(node=AgentNodeName.RETRIEVE.value, detail=detail)],
        }

    async def grade_context_node(
        graph_state: AgentGraphState,
    ) -> dict[str, Any]:
        candidates = graph_state["retrieved_chunks"][
            : dependencies.settings.context_max_chunks
        ]
        if candidates:
            grade = await dependencies.grounding_model.grade_context(
                question=graph_state["question"],
                chunks=candidates,
            )
            known_chunk_ids = {chunk.chunk_id for chunk in candidates}
            supporting_chunk_ids = list(
                dict.fromkeys(
                    chunk_id
                    for chunk_id in grade.supporting_chunk_ids
                    if chunk_id in known_chunk_ids
                )
            )
            if grade.answerable and supporting_chunk_ids:
                grade = grade.model_copy(
                    update={"supporting_chunk_ids": supporting_chunk_ids}
                )
            else:
                grade = ContextGrade(
                    answerable=False,
                    supporting_chunk_ids=[],
                    reason="Retrieved chunks do not explicitly answer the question.",
                )
        else:
            grade = ContextGrade(
                answerable=False,
                supporting_chunk_ids=[],
                reason="No chunks passed the retrieval threshold.",
            )

        logger.info(
            f"[AgentGraph] Context grade answerable={grade.answerable} "
            f"supporting_chunks={len(grade.supporting_chunk_ids)}"
        )
        return {
            "context_grade": grade,
            "trace": [
                TraceStep(
                    node=AgentNodeName.GRADE_CONTEXT.value,
                    detail=(
                        f"answerable={str(grade.answerable).lower()}, "
                        f"supporting_chunks={len(grade.supporting_chunk_ids)}"
                    ),
                )
            ],
        }

    async def generate_answer_node(
        graph_state: AgentGraphState,
    ) -> dict[str, Any]:
        grade = graph_state["context_grade"]
        if grade is None or not grade.answerable:
            raise RuntimeError("Answer generation reached without sufficient context")

        supporting_ids = set(grade.supporting_chunk_ids)
        supporting_chunks = [
            chunk
            for chunk in graph_state["retrieved_chunks"]
            if chunk.chunk_id in supporting_ids
        ]
        generated_answer = await dependencies.grounding_model.generate_answer(
            question=graph_state["question"],
            chunks=supporting_chunks,
        )
        logger.info(
            f"[AgentGraph] Generated answer citations="
            f"{len(generated_answer.cited_chunk_ids)}"
        )
        return {
            "answer": generated_answer.answer,
            "generated_citation_ids": generated_answer.cited_chunk_ids,
            "trace": [
                TraceStep(
                    node=AgentNodeName.GENERATE_ANSWER.value,
                    detail=(
                        "Generated a structured answer with "
                        f"{len(generated_answer.cited_chunk_ids)} citation IDs"
                    ),
                )
            ],
        }

    def refuse_answer_node(graph_state: AgentGraphState) -> dict[str, Any]:
        logger.info("[AgentGraph] Refusing because context is insufficient")
        return {
            "answer": SAFE_FALLBACK_ANSWER,
            "answer_status": AnswerStatus.NOT_FOUND,
            "citations": [],
            "generated_citation_ids": [],
            "trace": [
                TraceStep(
                    node=AgentNodeName.REFUSE_ANSWER.value,
                    detail="Returned the deterministic insufficient-context response",
                )
            ],
        }

    def validate_citations_node(
        graph_state: AgentGraphState,
    ) -> dict[str, Any]:
        grade = graph_state["context_grade"]
        approved_ids = set(grade.supporting_chunk_ids if grade else [])
        generated_ids = graph_state["generated_citation_ids"]
        unique_generated_ids = list(dict.fromkeys(generated_ids))
        generated_id_set = set(unique_generated_ids)
        citations_are_valid = bool(generated_id_set) and (
            generated_id_set == approved_ids
        )

        chunks_by_id = {
            chunk.chunk_id: chunk for chunk in graph_state["retrieved_chunks"]
        }
        citations_are_valid = citations_are_valid and all(
            chunk_id in chunks_by_id for chunk_id in unique_generated_ids
        )
        if not citations_are_valid:
            logger.warning("[AgentGraph] Generated citation IDs failed validation")
            return {
                "answer": SAFE_FALLBACK_ANSWER,
                "answer_status": AnswerStatus.NOT_FOUND,
                "citations": [],
                "trace": [
                    TraceStep(
                        node=AgentNodeName.VALIDATE_CITATIONS.value,
                        detail="Citation validation failed closed",
                    )
                ],
            }

        citations = [
            _citation_from_chunk(chunks_by_id[chunk_id])
            for chunk_id in unique_generated_ids
        ]
        return {
            "answer_status": AnswerStatus.ANSWERED,
            "citations": citations,
            "trace": [
                TraceStep(
                    node=AgentNodeName.VALIDATE_CITATIONS.value,
                    detail=f"Validated {len(citations)} server-derived citations",
                )
            ],
        }

    graph_builder = StateGraph(AgentGraphState)
    graph_builder.add_node(
        AgentNodeName.RETRIEVE.value,
        RunnableLambda(retrieve_node),
    )
    graph_builder.add_node(
        AgentNodeName.GRADE_CONTEXT.value,
        RunnableLambda(grade_context_node),
    )
    graph_builder.add_node(
        AgentNodeName.GENERATE_ANSWER.value,
        RunnableLambda(generate_answer_node),
    )
    graph_builder.add_node(
        AgentNodeName.REFUSE_ANSWER.value,
        RunnableLambda(refuse_answer_node),
    )
    graph_builder.add_node(
        AgentNodeName.VALIDATE_CITATIONS.value,
        RunnableLambda(validate_citations_node),
    )

    graph_builder.add_edge(START, AgentNodeName.RETRIEVE.value)
    graph_builder.add_edge(
        AgentNodeName.RETRIEVE.value,
        AgentNodeName.GRADE_CONTEXT.value,
    )
    graph_builder.add_conditional_edges(
        AgentNodeName.GRADE_CONTEXT.value,
        _route_after_context_grade,
        {
            AgentNodeName.GENERATE_ANSWER.value: AgentNodeName.GENERATE_ANSWER.value,
            AgentNodeName.REFUSE_ANSWER.value: AgentNodeName.REFUSE_ANSWER.value,
        },
    )
    graph_builder.add_edge(
        AgentNodeName.GENERATE_ANSWER.value,
        AgentNodeName.VALIDATE_CITATIONS.value,
    )
    graph_builder.add_edge(AgentNodeName.VALIDATE_CITATIONS.value, END)
    graph_builder.add_edge(AgentNodeName.REFUSE_ANSWER.value, END)
    return graph_builder.compile()


async def run_qa_graph(
    *,
    graph: CompiledStateGraph,
    question: str,
    include_trace: bool,
    recursion_limit: int,
) -> AskResponse:
    initial_state = AgentGraphState(
        question=question,
        retrieved_chunks=[],
        context_grade=None,
        answer=SAFE_FALLBACK_ANSWER,
        answer_status=AnswerStatus.NOT_FOUND,
        citations=[],
        generated_citation_ids=[],
        trace=[],
    )
    try:
        final_state = await graph.ainvoke(
            initial_state,
            config={"recursion_limit": recursion_limit},
        )
    except GraphRecursionError:
        logger.exception(
            f"[AgentGraph] Recursion limit reached limit={recursion_limit}"
        )
        return AskResponse(
            answer=SAFE_FALLBACK_ANSWER,
            status=AnswerStatus.NOT_FOUND,
            citations=[],
            trace=(
                [
                    TraceStep(
                        node="recursion_guard",
                        detail=f"Stopped at the configured limit of {recursion_limit}",
                    )
                ]
                if include_trace
                else None
            ),
        )

    return AskResponse(
        answer=final_state["answer"],
        status=final_state["answer_status"],
        citations=final_state["citations"],
        trace=final_state["trace"] if include_trace else None,
    )


def _route_after_context_grade(
    graph_state: AgentGraphState,
) -> Literal["generate_answer", "refuse_answer"]:
    grade = graph_state["context_grade"]
    if grade is not None and grade.answerable and grade.supporting_chunk_ids:
        return AgentNodeName.GENERATE_ANSWER.value
    return AgentNodeName.REFUSE_ANSWER.value


def _citation_from_chunk(chunk: RetrievedChunk) -> Citation:
    return Citation(
        chunk_id=chunk.chunk_id,
        source_path=chunk.source_path,
        source_file=chunk.source_file,
        document_title=chunk.document_title,
        section=chunk.section,
        chunk_index=chunk.chunk_index,
        score=chunk.score,
        text=chunk.text,
    )
