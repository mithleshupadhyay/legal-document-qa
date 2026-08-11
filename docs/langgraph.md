# LangGraph workflow

The Q&A API runs a small, bounded `StateGraph`. Retrieval finds semantically
similar chunks, a dedicated Gemini grader checks whether those chunks
explicitly answer the whole question, and the separately configured answer
model runs only after that sufficiency check passes.

```mermaid
flowchart TD
    start_node([START]) --> retrieve[retrieve]
    retrieve --> grade[grade_context]
    grade -->|"grade exists; answerable=true; support IDs non-empty"| generate[generate_answer]
    grade -->|"otherwise"| refuse[refuse_answer]
    generate --> validate["validate_citations<br/>complete valid ID set: answered<br/>otherwise: fail closed"]
    validate --> end_node([END])
    refuse --> end_node
```

## Nodes

### `retrieve`

Embeds the normalized question with `GEMINI_EMBEDDING_MODEL` and searches
Pinecone using the configured `RETRIEVAL_TOP_K`. Pinecone applies the namespace
and minimum-score filter before the resulting `RetrievedChunk` objects enter
graph state. The node records the retrieved count plus chunk IDs and similarity
scores in the safe trace.

### `grade_context`

Takes at most `CONTEXT_MAX_CHUNKS` candidates, six by default. With no
candidates, it creates an unanswerable grade without calling the model.
Otherwise, `GEMINI_GRADING_MODEL` (`gemini-3.5-flash` by default) decides
whether the evidence explicitly supports every material part of the question
and returns `answerable`, `supporting_chunk_ids`, and a short reason.

The node then filters the returned IDs against the actual candidate IDs and
removes duplicates. It accepts the grade only when `answerable` is true and at
least one known supporting ID remains. An unknown-only, empty, or explicitly
unanswerable result is converted to an unanswerable grade with no supporting
IDs.

### Conditional route after grading

The routing predicate is exactly:

```python
grade is not None and grade.answerable and bool(grade.supporting_chunk_ids)
```

When true, the graph routes to `generate_answer`. Every other state routes to
`refuse_answer`.

Vector similarity alone cannot make this decision safely. For example, a
question asking for the penalty for breaching Priya's non-compete can retrieve
the non-compete clause with a very high score because it is topically similar.
That clause states the restriction but does not state a penalty. The LLM
sufficiency grader checks explicit answer support rather than topical
similarity, so this question follows the refusal branch instead of inviting an
inference or hallucination.

### `generate_answer`

Selects only the retrieved chunks whose IDs were approved by the context
grader. `GEMINI_ANSWER_MODEL` (`gemini-3.6-flash` by default) receives those
chunks and returns a structured answer plus `cited_chunk_ids`. Reaching this
node without an answerable grade is treated as an internal error.

### `validate_citations`

Deduplicates the generated citation IDs and validates that the resulting set is
non-empty, exactly equals the full set of IDs approved by the context grader,
and every ID maps to a chunk retrieved during this run. Citing only some of the
approved evidence is treated as under-citation and is not accepted.

The answer model never supplies citation paths, titles, sections, scores, or
excerpt text. After validation, the server constructs each `Citation` directly
from the corresponding `RetrievedChunk`. If any generated ID is unknown or
unapproved, any approved ID is omitted, or the generated list is empty,
validation fails closed: the generated answer is replaced with the fixed
refusal, status becomes `not_found`, and citations are empty.

### `refuse_answer`

Returns the deterministic response:

> I could not find enough information in the indexed documents to answer that
> question.

It always sets status to `not_found` and returns an empty citation list.

## Model roles

| Stage | Setting | Default |
| --- | --- | --- |
| Document and query embeddings | `GEMINI_EMBEDDING_MODEL` | `gemini-embedding-001` |
| Evidence sufficiency | `GEMINI_GRADING_MODEL` | `gemini-3.5-flash` |
| Grounded answer generation | `GEMINI_ANSWER_MODEL` | `gemini-3.6-flash` |

The grader and answer model are configured independently, but both return
structured JSON that is validated before graph state is updated.

## Graph state

`AgentGraphState` carries these keys between nodes:

| Key | Meaning |
| --- | --- |
| `question` | Normalized user question received by the graph. |
| `retrieved_chunks` | Pinecone matches that passed retrieval validation and score filtering. |
| `context_grade` | Structured sufficiency decision and approved supporting chunk IDs. |
| `answer` | Generated answer or the fixed insufficient-context response. |
| `answer_status` | Either `answered` or `not_found`. |
| `citations` | Server-derived citations after validation; otherwise empty. |
| `generated_citation_ids` | Chunk IDs selected by the generation model before validation. |
| `trace` | Append-only safe activity summaries from graph nodes. |

The `trace` field uses an additive reducer, so each visited node appends its
own `TraceStep` without overwriting earlier steps.

## Hard execution bound

`GRAPH_RECURSION_LIMIT=8` is passed to LangGraph on every invocation as
`config={"recursion_limit": 8}`. The current graph is acyclic, but this remains
a hard safety bound against a future accidental loop or incorrect edge. If
LangGraph raises `GraphRecursionError`, the API returns the same fixed refusal,
`not_found`, and no citations. When tracing is requested, it adds only a
`recursion_guard` activity noting the configured limit.

The API also wraps the complete graph invocation in a separate wall-clock
deadline. `QA_REQUEST_TIMEOUT_SECONDS=90` bounds the combined embedding,
retrieval, grading, generation, and validation workflow. If that deadline or a
provider timeout is reached, `/ask` returns HTTP `504` with a generic message;
partial graph output is not returned.

## Safe trace, not chain-of-thought

Clients receive trace data only when `include_trace=true`. Trace entries report
operational facts such as visited node, retrieved chunk IDs and scores,
candidate counts, the sufficiency boolean, citation counts, validation outcome,
and recursion-guard activation. They do not include prompts, document-wide
context, the grader's free-form reason, hidden model reasoning, or
chain-of-thought. With `include_trace=false`, the API returns `trace: null`.
