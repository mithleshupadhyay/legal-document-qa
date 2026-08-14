# Legal Document Q&A

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![Poetry](https://img.shields.io/badge/poetry-dependency%20management-blue.svg)](https://python-poetry.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-HTTP%20API-green.svg)](https://fastapi.tiangolo.com/)

A grounded question-answering HTTP API over a small legal-style document
corpus. The service uses Python, FastAPI, LangGraph, Gemini embeddings,
separately configured Gemini grading and answer models, and the real Pinecone
service for vector storage and retrieval.

> All documents in this repository are fictional. This project is a retrieval
> demo, not legal advice, and must not be used with real client, Legixo
> production, or other confidential data.

## Submission

| Deliverable | Current Value |
|---|---|
| Git repository | [github.com/mithleshupadhyay/legal-document-qa](https://github.com/mithleshupadhyay/legal-document-qa) |
| 5–10 minute demo video | [Watch the unlisted YouTube walkthrough](https://youtu.be/Tx-wXLIYdDg) |
| Live Pinecone/Gemini evaluation score | **15/15 passed** on 11 August 2026 — see [eval/results.json](eval/results.json) |

The evaluated report is sanitized and safe to commit; no API keys, prompts, or
raw provider responses are recorded. The walkthrough follows the sequence in
[docs/demo-script.md](docs/demo-script.md).

## Quick Start

### Prerequisites

- Python 3.12
- [Poetry 1.8.2](https://python-poetry.org/docs/#installation)
- A Gemini API key with access to the configured embedding, grading, and answer
  models
- A Pinecone account and API key allowed to create a serverless index

The application creates its Pinecone index during ingestion when the index does
not already exist. No local or in-memory vector database is used.

### Installation

From the project root:

```bash
poetry install
cp .env.example .env
```

Replace the two dummy credentials in `.env`:

```dotenv
GEMINI_API_KEY=your-real-gemini-key
PINECONE_API_KEY=your-real-pinecone-key
```

The remaining defaults are enough for the supplied corpus. `.env` is ignored
by Git; never commit it or show its contents in a demo recording.

### Ingest The Corpus

```bash
poetry run ingest --reset
```

The command:

- reads UTF-8 Markdown and text files under `corpus/`,
- creates 16 section-aware chunks from the six supplied documents with the
  default settings,
- creates or validates a 768-dimensional cosine Pinecone index,
- clears only `PINECONE_NAMESPACE` when `--reset` is supplied,
- embeds and upserts every chunk with citation metadata, and
- waits for Pinecone's namespace count to reflect the reset and final writes.

The default index is `legal-document-qa` in AWS `us-east-1`, under namespace
`sample-corpus-v1`. The index, cloud, region, namespace, and vector dimension
are configurable in `.env`.

### Start The API

```bash
poetry run uvicorn legal_document_qa.main:app \
  --reload --host 0.0.0.0 --port 8000
```

In another terminal, verify that the configured index and namespace are ready:

```bash
curl --fail http://127.0.0.1:8000/readiness
```

Interactive OpenAPI documentation is available at
<http://127.0.0.1:8000/docs>.

### Ask A Grounded Question

Questions are accepted through HTTP only:

```bash
curl --request POST http://127.0.0.1:8000/ask \
  --header 'Content-Type: application/json' \
  --data '{
    "question": "What notice period applies when Priya leaves Bluecrest?",
    "include_trace": true
  }'
```

An answerable response has `status: "answered"` and one or more citations
containing the exact Pinecone chunk text and source metadata used for the
answer.

Now ask for a fact the documents do not state:

```bash
curl --request POST http://127.0.0.1:8000/ask \
  --header 'Content-Type: application/json' \
  --data '{"question": "Who won civil suit CV-2024-8812?"}'
```

The case number retrieves topically relevant material, but the corpus does not
state a winner. The expected response path is therefore:

```json
{
  "answer": "I could not find enough information in the indexed documents to answer that question.",
  "status": "not_found",
  "citations": [],
  "trace": null
}
```

The repository has no CLI for interactive Q&A. The `ingest` command loads the
corpus, while the `evaluate` command exercises the same public `POST /ask` HTTP
endpoint used above.

## Features

- Deterministic loading, normalization, section-aware chunking, and UUIDv5
  chunk identifiers
- Gemini document and query embeddings with validated dimensions, plus
  independently configurable grading and answer models
- Real Pinecone serverless index creation, metadata upsert, namespace search,
  and score filtering
- A LangGraph `StateGraph` with separate retrieval, evidence grading,
  generation, refusal, and citation-validation nodes
- A conditional good-context versus insufficient-context branch
- Server-derived citations tied to retrieved chunks rather than model-written
  file paths or excerpts
- Fixed refusal for missing evidence, invalid citations, or recursion-limit
  exhaustion
- A whole-workflow timeout and a LangGraph recursion bound
- FastAPI request validation, health endpoints, OpenAPI documentation, and
  optional safe execution traces
- Unit, graph, ingestion, API, provider-adapter, and evaluation-runner tests
- Docker and CI configuration for reviewer-friendly setup

## Architecture

### Ingestion

```text
Markdown / text files
        │
        ▼
load → normalize → split by section and natural boundary
        │
        ▼
Gemini document embeddings
        │
        ▼
Pinecone vectors + exact chunk and source metadata
```

### Question Answering

```text
POST /ask
    │
    ▼
retrieve → grade_context ─┬─ sufficient → generate_answer → validate_citations → answered
                          └─ insufficient → refuse_answer ────────────────────→ not_found
```

The branch is based on evidence sufficiency, not vector similarity alone.
`grade_context` must mark the question answerable and identify at least one
known supporting chunk before generation is allowed. `GRAPH_RECURSION_LIMIT=8`
is supplied to every graph invocation as a hard execution bound, even though
the current graph is acyclic.

By default, `gemini-3.5-flash` performs the sufficiency grade and
`gemini-3.6-flash` writes the answer. These roles use separate settings so they
can be changed independently without changing the graph.

The complete node map, state keys, exact branch predicate, citation guard, and
trace policy are documented in
[docs/langgraph.md](docs/langgraph.md).

## API

### `POST /ask`

Request:

```json
{
  "question": "What does Section 22 say about interest?",
  "include_trace": false
}
```

`question` is required, whitespace-normalized, and limited to 3–2,000
characters. `include_trace` defaults to `false`.

Answered response shape:

```json
{
  "answer": "An answer generated only from the supporting text.",
  "status": "answered",
  "citations": [
    {
      "chunk_id": "a-deterministic-chunk-id",
      "source_path": "04_statute_style_excerpt_fictional.md",
      "source_file": "04_statute_style_excerpt_fictional.md",
      "document_title": "Fictional statute excerpt",
      "section": "Section 22 — Interest on delayed payments",
      "chunk_index": 1,
      "score": 0.82,
      "text": "The exact normalized text stored with this Pinecone vector."
    }
  ],
  "trace": null
}
```

The answer, ID, score, and text above illustrate the JSON shape. Live wording
and similarity scores depend on the provider response and indexed corpus.

The generation model returns an answer and chunk IDs only. Application code
accepts the answer only when the deduplicated generated ID set exactly equals
the full supporting ID set approved by the grader, and every ID maps to a
retrieved chunk. It then builds `source_path`, `source_file`, title, section,
score, and excerpt text from those retrieved records. Unknown citations,
unapproved citations, empty citations, and under-citation all fail closed to
`not_found` with no citations.

| HTTP Status | Meaning |
|---|---|
| `200` | A grounded `answered` response or an honest `not_found` response |
| `422` | The question is blank, too short, or too long |
| `502` | A Gemini or Pinecone operation failed |
| `503` | Provider configuration is incomplete |
| `504` | A provider or the complete question-answering workflow timed out |

When `include_trace=true`, the response includes visited node names,
retrieval counts, chunk IDs and scores, grading outcome, and citation counts.
It does not expose prompts, grader reasoning, secrets, or chain-of-thought.

### Health Endpoints

| Endpoint | Purpose |
|---|---|
| `GET /health` | Confirms that the API process is running |
| `GET /liveness` | Reports process status and uptime |
| `GET /readiness` | Validates provider configuration, Pinecone index configuration, and a non-empty namespace |

`/readiness` returns HTTP 503 until valid credentials are configured, the
index exists, and at least one vector is visible in the configured namespace.
The API process itself can still start so that health diagnostics remain
available.

## Pinecone Index And Repeat Ingestion

### Index Creation

`poetry run ingest --reset` calls the real Pinecone client. If
`PINECONE_INDEX_NAME` does not exist, the application creates a serverless
index with:

- dimension `EMBEDDING_DIMENSION`, 768 by default,
- cosine similarity,
- `PINECONE_CLOUD` and `PINECONE_REGION`, and
- deletion protection disabled for this take-home index.

If an existing index uses a different dimension or metric, ingestion stops
with a configuration error. Set a new `PINECONE_INDEX_NAME` or manually
recreate the incompatible take-home index. The application never deletes an
entire index.

### Stored Metadata

Each vector stores flat metadata containing:

- `chunk_id`, `document_id`, and `chunk_index`,
- relative `source_path` and `source_file`,
- `document_title` and section path,
- exact normalized chunk `text` and its SHA-256 hash,
- start and end character offsets,
- embedding model, and
- chunking version.

This is the same metadata used to construct API citations.

### Running Ingestion Twice

Document and chunk IDs use UUIDv5 over the normalized relative source path and
chunk index. Re-ingesting unchanged files therefore upserts the same Pinecone
IDs instead of creating duplicates.

Without `--reset`, removed or re-chunked source files can leave stale vectors in
the namespace. For exact synchronization, use `--reset`. It:

1. deletes only the configured namespace,
2. waits until that namespace reports zero vectors,
3. upserts the current deterministic chunk set, and
4. waits until the exact final count is visible.

Both data-freshness waits are bounded. If a reset run is interrupted after
deletion, rerun the same command.

## Configuration

Start from the dummy-only [.env.example](.env.example). The application rejects
empty and obvious placeholder credentials before creating provider clients.

| Variable | Default | Purpose |
|---|---:|---|
| `APP_NAME` | `Legal Document Q&A` | OpenAPI and health service name |
| `APP_VERSION` | `0.1.0` | Reported application version |
| `APP_ENV` | `development` | Runtime environment label |
| `LOGGING_LEVEL` | `INFO` | Python logging level |
| `GEMINI_API_KEY` | dummy value | Gemini credential; must be replaced |
| `GEMINI_GRADING_MODEL` | `gemini-3.5-flash` | Structured context-sufficiency grader |
| `GEMINI_ANSWER_MODEL` | `gemini-3.6-flash` | Structured grounded-answer generator |
| `GEMINI_EMBEDDING_MODEL` | `gemini-embedding-001` | Document and query embedding model |
| `EMBEDDING_DIMENSION` | `768` | Embedding length; must match Pinecone |
| `GEMINI_TEMPERATURE` | `0.0` | Answer-generation temperature |
| `GEMINI_MAX_OUTPUT_TOKENS` | `800` | Structured answer output limit |
| `PROVIDER_TIMEOUT_SECONDS` | `45` | Gemini and Pinecone operation timeout |
| `PINECONE_API_KEY` | dummy value | Pinecone credential; must be replaced |
| `PINECONE_INDEX_NAME` | `legal-document-qa` | Serverless index name |
| `PINECONE_NAMESPACE` | `sample-corpus-v1` | Isolated corpus namespace |
| `PINECONE_CLOUD` | `aws` | Pinecone serverless cloud |
| `PINECONE_REGION` | `us-east-1` | Pinecone serverless region |
| `PINECONE_INDEX_READY_TIMEOUT_SECONDS` | `60` | Index provisioning wait bound |
| `RETRIEVAL_TOP_K` | `6` | Pinecone matches requested per question |
| `RETRIEVAL_MIN_SCORE` | `0.35` | Initial cosine-score filter |
| `CONTEXT_MAX_CHUNKS` | `6` | Maximum candidates passed to the grader |
| `GRAPH_RECURSION_LIMIT` | `8` | LangGraph super-step safety bound |
| `QA_REQUEST_TIMEOUT_SECONDS` | `90` | Whole graph wall-clock deadline |
| `CORPUS_PATH` | `corpus` | Ingestion source directory |
| `CHUNK_SIZE` | `900` | Maximum characters per chunk |
| `CHUNK_OVERLAP` | `120` | Fallback split overlap |
| `EMBEDDING_BATCH_SIZE` | `16` | Gemini embedding batch size |
| `PINECONE_UPSERT_BATCH_SIZE` | `100` | Pinecone upsert batch size |

Run ingestion with `--reset` after changing the embedding model, embedding
dimension, chunk size, overlap, corpus contents, or chunking implementation.

## Evaluation And Tests

### Local Quality Checks

No external credentials are required for the automated test suite:

```bash
make check
```

This runs the unit and HTTP contract tests, Ruff, mypy, Poetry metadata
validation, and `git diff --check`. Tests inject local fakes at provider
boundaries; production wiring still uses Gemini and the real Pinecone client.

Individual commands are also available:

```bash
make test
make lint
make typecheck
poetry check
```

### HTTP Evaluation Set

[eval/test_cases.json](eval/test_cases.json) contains 15 questions:

- 11 single-document answerable cases,
- one answerable case requiring citations from two documents, and
- three relevant-but-unsupported or out-of-corpus refusal cases.

The set covers all six supplied corpus files. Every checked-in case is
marked `pass` with a short note from the final live run. On 11 August 2026, all
15 cases passed through the running HTTP API: 12 grounded answers matched the
required facts and citation-source sets, while all three unsupported questions
returned `not_found` with empty citations. The sanitized evidence is committed
in [eval/results.json](eval/results.json).

After ingestion and API startup:

```bash
poetry run evaluate \
  --api-url http://127.0.0.1:8000 \
  --request-interval 15
```

The evaluator calls `POST /ask` for each row and writes a structured report to
`eval/results.json`. It checks HTTP and response schemas, answer status,
citation structure, the exact expected source-file set, expected-fact
diagnostics for in-corpus questions, and empty citations for refusal cases.
The fact matcher is only a diagnostic; review answer wording and evidence
manually before recording final pass/fail notes.

The evaluator's default per-request timeout is 120 seconds. That exceeds the
default 90-second whole-graph API deadline so the server can return its own
bounded timeout response first. `--request-interval` adds a minimum pause
between cases; its default is zero. The 15-second interval above is a
reviewer-friendly starting point for rate-limited or free-tier credentials.
Adjust it to the limits of the Gemini project being used.

## Docker

Docker is optional; Gemini and Pinecone remain managed external services.

```bash
# Build the multi-stage Python 3.12 image
docker compose build

# Load the corpus into the configured Pinecone namespace
docker compose run --rm api \
  python -m legal_document_qa.ingestion.cli --reset

# Start the API
docker compose up -d

# Verify the same readiness contract used by container health checks
curl --fail http://127.0.0.1:8000/readiness
```

Compose reads `.env` when it exists and publishes host port 8000 by default.
Use a different host port or environment file without editing the Compose file:

```bash
APP_PORT=8080 ENV_FILE=.env.local docker compose up -d
```

The runtime image installs main dependencies only, runs as a non-root user, and
uses `/readiness` for its health check. Missing keys, a missing index, or an
empty namespace therefore keeps the container unhealthy rather than presenting
the API as ready.

Useful lifecycle commands:

```bash
docker compose logs --follow api
docker compose down
```

No Pinecone, Gemini, or fake vector-store service is added to the local stack.

## Repository Layout

```text
.
├── .env.example                     Dummy-only runtime configuration
├── .github/workflows/ci.yml         Tests, lint, typing, and metadata checks
├── corpus/                          Six fictional source documents
├── docs/
│   ├── demo-script.md               5–10 minute recording checklist
│   └── langgraph.md                 Nodes, state, branch, limits, and trace
├── eval/test_cases.json             Fifteen HTTP evaluation cases
├── src/legal_document_qa/
│   ├── agent/graph.py               LangGraph workflow and citation guard
│   ├── api/                         FastAPI Q&A and health routes
│   ├── ingestion/                   Loader, chunker, pipeline, and CLI
│   ├── llm/gemini.py                Embeddings, grading, and generation
│   ├── retrieval/pinecone_store.py  Async Pinecone adapter
│   └── shared/                      Settings, dependencies, and schemas
├── tests/unit/                      Mirrored isolated test suite
├── Dockerfile                       Multi-stage non-root API image
├── docker-compose.yml               Single API service
├── Makefile                         Common development commands
└── pyproject.toml                   Dependencies and command entry points
```

## Documentation

| Document | Purpose |
|---|---|
| [LangGraph Workflow](docs/langgraph.md) | Graph diagram, nodes, state, branch predicate, execution limits, citation validation, and safe traces |
| [Demo Recording Script](docs/demo-script.md) | Timed setup, ingestion, API, refusal, graph, and evaluation walkthrough |
| [Evaluation Cases](eval/test_cases.json) | Questions, expected facts, expected citation files, and current run notes |
| [Environment Template](.env.example) | Dummy values and every required runtime setting |

## Deliberate Scope And Production Follow-Ups

This take-home concentrates on retrieval grounding, citation integrity, an
explicit LangGraph branch, and reproducible reviewer setup. It deliberately
does not include:

- authentication, authorization, tenant isolation, or rate limiting,
- hybrid BM25 retrieval, a reranker, or LangSmith,
- PDF/OCR parsing or image extraction,
- background ingestion jobs or a queue,
- provider retry budgets or a circuit breaker, or
- legal correctness or production compliance guarantees.

The LLM sufficiency grader protects the relevant-but-unanswerable path at the
cost of another model call. It is still probabilistic. A production legal
system should add tenant-scoped indexes, audit logs, a secret manager,
provider-level resilience, prompt and model version tracking, human review, and
a larger human-graded faithfulness and citation evaluation set.

## Troubleshooting

| Symptom | Check |
|---|---|
| `/ask` returns HTTP 503 | Replace both dummy API keys and restart the API so provider services are created |
| `/readiness` returns HTTP 503 | Read its dependency details, then run `poetry run ingest --reset` and confirm the configured namespace is non-empty |
| Ingestion reports a dimension or metric mismatch | Use an index matching `EMBEDDING_DIMENSION` and cosine similarity, or choose a new take-home index name |
| A changed corpus still returns old chunks | Re-ingest with `--reset`; an ordinary deterministic upsert does not remove stale IDs |
| `/ask` returns HTTP 502 | Check Gemini/Pinecone credentials, model access, region, connectivity, and provider logs |
| `/ask` returns HTTP 504 | Check provider latency and timeout settings; the API intentionally returns no partial graph result |
| Gemini returns a quota or rate-limit error during evaluation | Wait for the provider window to reset, then rerun with a larger `--request-interval` |
| Docker reports the API as unhealthy | Confirm the Compose environment file is present, ingestion completed, and `curl /readiness` succeeds |

## License

No license file is included. This repository was prepared for review as a
take-home assignment.

---

Built by Mithlesh Upadhyay for the Legixo Thinklabs take-home assignment.
