# Demo recording script

Target length: 7–8 minutes. Use a terminal with large text, hide `.env`, disable
desktop notifications, and verify no key is visible in command history.

## 0:00–0:45 — Purpose and safety

- Show the README title and fictional-data disclaimer.
- Explain: questions go through an HTTP API; answers must be supported by stored
  chunks; missing facts return `not_found` with no citations.

## 0:45–1:30 — Setup

- Show `.env.example`, not `.env`.
- Point out the Gemini embedding, grading, and answer models, 768-dimensional
  embeddings, Pinecone index, namespace, score threshold, and graph recursion
  limit.
- Run `poetry install` only if it will finish quickly; otherwise show that the
  locked environment is already installed.

## 1:30–2:15 — Ingestion

- Run `poetry run ingest --reset`.
- Point out six documents and 16 upserted chunks in the logs.
- Explain deterministic UUIDv5 IDs and namespace-only replacement.
- If time allows, rerun ingestion and show the same final count.

## 2:15–2:45 — Start the API

- Run the Uvicorn command from the README.
- Open `/readiness` and `/docs`, then locate `POST /ask`.

## 2:45–4:45 — Grounded answers

Call at least three questions that exercise different documents:

1. `What notice period applies when Priya leaves Bluecrest?`
2. `What does Section 22 permit when a contract fixes no interest rate?`
3. `What was Northfield's settlement offer and the client's counter-instruction?`

For each response, point to `status`, `chunk_id`, `source_file`, section, score,
and exact stored `text`. Briefly open the matching corpus file to show that the
citation is real.

## 4:45–5:30 — Honest refusal

Ask `Who won civil suit CV-2024-8812?`.

- The case number retrieves relevant text, so this is stronger than a random
  unrelated question.
- Show `status: not_found` and `citations: []`.
- Explain that the sufficiency grader checks whether the requested outcome is
  explicit; similarity alone cannot answer it.

## 5:30–6:30 — LangGraph

- Open `docs/langgraph.md`, then `src/legal_document_qa/agent/graph.py`.
- Point to `StateGraph`, `add_conditional_edges`, the good and bad routes, the
  server-side citation validator, and `recursion_limit=8` at invocation.
- Mention that trace output contains operational facts, not chain-of-thought.

## 6:30–7:15 — Evaluation and engineering checks

- Show the documented command
  `poetry run evaluate --api-url http://127.0.0.1:8000 --request-interval 15`
  and explain that pacing protects constrained provider tiers. Do not wait for
  the full suite during the recording.
- Open the checked-in `eval/results.json` from the reviewed live run. Show the
  15/15 summary, the cross-document case, and the three adversarial
  out-of-corpus cases.
- Run `make check`; the local provider fakes keep this step quick and
  deterministic.

## 7:15–7:45 — Trade-offs

- Dense Pinecone retrieval only; hybrid BM25 and reranking are production
  follow-ups.
- No authentication or tenant isolation in this bounded take-home.
- The grader adds latency but protects against relevant-yet-unanswerable prompts.
- Close with the repository URL and README setup path.
