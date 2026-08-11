# Legal Document Q&A

A grounded question-answering HTTP API over a fictional legal-style document
corpus. The service uses Python, LangGraph, Gemini embeddings and generation,
and the real Pinecone service.

> All documents in this repository are fictional. This project is a retrieval
> demo, not legal advice, and must not be used with real client or production
> data.

## What it does

- Loads Markdown or UTF-8 text files and splits them at document sections and
  natural text boundaries.
- Creates deterministic chunk IDs and stores each exact chunk plus its source
  metadata in Pinecone.
- Retrieves candidate chunks for a question, then separately checks whether
  those chunks explicitly contain the requested fact.
- Uses a real LangGraph conditional edge to either generate a grounded answer
  or return a fixed not-found response.
- Builds citations in application code from retrieved Pinecone records. The
  model cannot invent a source path, excerpt, or chunk ID that reaches the API.

The supplied corpus produces 16 section-aware chunks from six documents with
the default settings.

## Architecture

```text
Markdown files
    │
    ├─ load → normalize → section-aware chunk → Gemini embed → Pinecone upsert
    │
Question (POST /ask)
    │
    └─ LangGraph: retrieve → grade context ─┬─ sufficient → generate → validate citations
                                            └─ insufficient → refuse
```

The graph, state, branch predicate, and recursion guard are documented in
[docs/langgraph.md](docs/langgraph.md).

## Prerequisites

- Python 3.12
- [Poetry 1.8.2](https://python-poetry.org/docs/#installation)
- A Gemini API key with access to the configured generation and embedding models
- A Pinecone account and API key that can create a serverless index

The ingestion command creates the Pinecone index automatically when it does not
exist. With the default `.env.example`, it creates a 768-dimension, cosine
serverless index named `legal-document-qa` in AWS `us-east-1`.

## Quick start

1. Install dependencies.

   ```bash
   poetry install
   ```

2. Create your local environment file and replace only the dummy key values.

   ```bash
   cp .env.example .env
   ```

   At minimum, set:

   ```dotenv
   GEMINI_API_KEY=your-real-key
   PINECONE_API_KEY=your-real-key
   ```

   `.env` is ignored by Git. Never commit or show real keys in the demo video.

3. Ingest the fictional corpus.

   ```bash
   poetry run ingest --reset
   ```

   The command loads `corpus/`, creates or validates the Pinecone index, deletes
   only `PINECONE_NAMESPACE`, embeds the chunks, and upserts them in batches. It
   never deletes the index or any other namespace. Before it exits, it waits for
   Pinecone's eventually consistent namespace count to show both the reset and
   the final 16 vectors.

4. Start the HTTP API.

   ```bash
   poetry run uvicorn legal_document_qa.main:app \
     --reload --host 0.0.0.0 --port 8000
   ```

5. Confirm readiness.

   ```bash
   curl --fail http://127.0.0.1:8000/readiness
   ```

6. Ask an answerable question.

   ```bash
   curl --request POST http://127.0.0.1:8000/ask \
     --header 'Content-Type: application/json' \
     --data '{
       "question": "What notice period applies when Priya leaves Bluecrest?",
       "include_trace": true
     }'
   ```

7. Check the out-of-corpus path.

   ```bash
   curl --request POST http://127.0.0.1:8000/ask \
     --header 'Content-Type: application/json' \
     --data '{"question": "Who won civil suit CV-2024-8812?"}'
   ```

   The second request returns HTTP 200 with `status: "not_found"`, the fixed
   insufficient-context answer, and an empty `citations` array. A topically
   relevant chunk is not enough: the grader requires explicit evidence for the
   requested fact.

Interactive OpenAPI documentation is available at
<http://127.0.0.1:8000/docs> while the server is running.

## API contract

### `POST /ask`

Request:

```json
{
  "question": "What does Section 22 say about interest?",
  "include_trace": false
}
```

Answered responses contain the complete set of citations selected by the model
from grader-approved chunk IDs and then validated against retrieved Pinecone
data. Missing even one approved ID fails closed:

```json
{
  "answer": "The answer generated from the supporting text.",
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

The score and abbreviated values above illustrate the response shape; live
values depend on the embedding service and index contents.

Status behavior:

| HTTP status | Meaning |
|---|---|
| `200` | Grounded answer or an honest `not_found` result |
| `422` | Invalid, blank, or oversized question |
| `502` | Gemini or Pinecone request failed |
| `503` | Provider configuration is incomplete |
| `504` | An upstream provider timed out |

`include_trace` exposes node names, counts, chunk IDs, and scores for debugging.
It does not expose prompts, document bodies beyond citations, secrets, or model
chain-of-thought.

### Health endpoints

- `GET /health` checks that the API process is running.
- `GET /liveness` includes process uptime.
- `GET /readiness` validates configuration and the Pinecone index status,
  dimension, metric, and configured namespace count. It returns 503 until
  ingestion has created the index and at least one vector is visible.

## Pinecone model and repeated ingestion

Each vector stores flat metadata containing:

- `chunk_id`, `document_id`, and `chunk_index`
- relative `source_path` and `source_file`
- `document_title` and section path
- exact normalized chunk `text` and its SHA-256 hash
- character offsets, embedding model, and chunking version

IDs use UUIDv5 over the normalized relative source path and chunk index. Running
ingestion again with unchanged files therefore produces the same IDs, and
Pinecone upsert replaces those points rather than duplicating them.

Use `--reset` for exact synchronization. It first clears only the configured
namespace, waits until the deletion is visible, then waits again after upsert
until exactly the expected chunk count is visible. Vectors for removed chunks
therefore cannot remain stale. Both waits are bounded by
`PROVIDER_TIMEOUT_SECONDS`. If a reset run is interrupted between deletion and
the final upsert, rerun the same command.

If an existing index has a different dimension or metric, ingestion fails with
a clear configuration error. Choose a new `PINECONE_INDEX_NAME`, or delete and
recreate the incompatible take-home index in Pinecone; the application never
deletes an index automatically.

## Environment variables

| Variable | Default | Purpose |
|---|---:|---|
| `APP_NAME` | `Legal Document Q&A` | OpenAPI and health service name |
| `APP_VERSION` | `0.1.0` | Reported service version |
| `APP_ENV` | `development` | Runtime environment label |
| `LOGGING_LEVEL` | `INFO` | Python logging level |
| `GEMINI_API_KEY` | dummy value | Gemini generation and embedding credential |
| `GEMINI_GENERATION_MODEL` | `gemini-2.5-flash` | Structured grading and answer model |
| `GEMINI_EMBEDDING_MODEL` | `gemini-embedding-001` | Document and query embedding model |
| `EMBEDDING_DIMENSION` | `768` | Vector length; must match Pinecone |
| `GEMINI_TEMPERATURE` | `0.0` | Answer generation randomness |
| `GEMINI_MAX_OUTPUT_TOKENS` | `800` | Maximum structured answer size |
| `PROVIDER_TIMEOUT_SECONDS` | `45` | Gemini and Pinecone request timeout |
| `PINECONE_API_KEY` | dummy value | Pinecone credential |
| `PINECONE_INDEX_NAME` | `legal-document-qa` | Serverless index name |
| `PINECONE_NAMESPACE` | `sample-corpus-v1` | Isolated corpus namespace |
| `PINECONE_CLOUD` | `aws` | Serverless cloud |
| `PINECONE_REGION` | `us-east-1` | Serverless region |
| `PINECONE_INDEX_READY_TIMEOUT_SECONDS` | `60` | Index provisioning wait bound |
| `RETRIEVAL_TOP_K` | `6` | Pinecone candidates requested |
| `RETRIEVAL_MIN_SCORE` | `0.35` | Initial cosine-score noise filter |
| `CONTEXT_MAX_CHUNKS` | `4` | Maximum chunks sent to the grader |
| `GRAPH_RECURSION_LIMIT` | `8` | LangGraph super-step safety bound |
| `QA_REQUEST_TIMEOUT_SECONDS` | `90` | Whole Q&A graph wall-clock deadline |
| `CORPUS_PATH` | `corpus` | Ingestion source directory |
| `CHUNK_SIZE` | `900` | Maximum characters per chunk |
| `CHUNK_OVERLAP` | `120` | Fallback split overlap |
| `EMBEDDING_BATCH_SIZE` | `16` | Gemini embedding batch size |
| `PINECONE_UPSERT_BATCH_SIZE` | `100` | Pinecone upsert batch size |

Changing the embedding model, dimension, chunk size, overlap, or chunking code
requires re-ingestion with `--reset`.

## Evaluation and tests

Run the local quality gates without external credentials:

```bash
make check
```

This runs unit/API/graph tests, Ruff, mypy, Poetry metadata validation, and
`git diff --check`. External services are replaced only inside unit tests; the
application itself always uses the real Pinecone client.

The 15-question self-test is [eval/test_cases.json](eval/test_cases.json). It
covers all six files, one two-document answer, and three adversarial not-found
questions. Every row is honestly marked `not_run` until it is exercised against
the real HTTP endpoint.

After ingestion and API startup, run:

```bash
poetry run evaluate --api-url http://127.0.0.1:8000
```

The evaluator calls `POST /ask` for every question and writes sanitized results
to `eval/results.json`. Its default per-request client timeout is 120 seconds,
which safely exceeds the API's 90-second whole-graph deadline. Review its fact
diagnostics manually before committing the final pass/fail notes; answer wording
can differ from the expected phrases.

## Docker

Build the image, ingest the corpus, and then start the API:

```bash
docker compose build
docker compose run --rm api python -m legal_document_qa.ingestion.cli --reset
docker compose up -d
```

The Compose file loads `.env` when present and publishes port 8000 by default.
Pinecone and Gemini remain managed external services; no fake vector database is
started locally. Container health uses `/readiness`, so missing credentials, a
missing index, or an empty configured namespace keeps the container unhealthy.

## Repository layout

```text
corpus/                         Six fictional source documents
docs/langgraph.md              Graph nodes, state, branch, and limits
eval/test_cases.json           Fifteen HTTP evaluation cases
src/legal_document_qa/
├── agent/graph.py              LangGraph workflow and citation guard
├── api/                        FastAPI Q&A and health routes
├── ingestion/                  Loader, chunker, pipeline, and CLI
├── llm/gemini.py               Embeddings, sufficiency grading, generation
├── retrieval/pinecone_store.py Real async Pinecone adapter
└── shared/                     Settings, dependencies, and typed schemas
tests/unit/                     Mirrored unit and HTTP contract tests
```

## Deliberate scope and production follow-ups

This take-home prioritizes explainable grounding and reproducible setup. It does
not include authentication, authorization, rate limiting, a job queue, hybrid
BM25 search, a reranker, OCR/PDF parsing, or LangSmith. A production legal
system should also add tenant-isolated namespaces, audit logs, secret-manager
integration, prompt/version tracking, human review, provider retry budgets, and
larger human-graded faithfulness and citation evaluations.

The LLM sufficiency grader handles questions that are relevant but not
answerable, at the cost of one extra model call. It is still probabilistic and
must be evaluated rather than treated as a legal correctness guarantee.

## Demo video

The required 5–10 minute submission video will be linked here after the live
Pinecone evaluation is complete.

**Demo URL:** `TO_BE_RECORDED_BEFORE_SUBMISSION`

Use [docs/demo-script.md](docs/demo-script.md) as the recording checklist.
