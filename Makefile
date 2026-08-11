SHELL := /usr/bin/env bash
.SHELLFLAGS := -euo pipefail -c

.PHONY: help setup ingest api test lint format typecheck poetry-check diff-check check

help:
	@printf '%s\n' "Available targets:"
	@printf '%s\n' "  make setup       Install locked Python dependencies"
	@printf '%s\n' "  make ingest      Rebuild the configured Pinecone namespace from corpus/"
	@printf '%s\n' "  make api         Start the FastAPI development server"
	@printf '%s\n' "  make test        Run the automated test suite"
	@printf '%s\n' "  make lint        Run Ruff checks"
	@printf '%s\n' "  make format      Format Python source and tests"
	@printf '%s\n' "  make typecheck   Run mypy on src/"
	@printf '%s\n' "  make check       Run tests, lint, typing, metadata, and diff checks"

setup:
	poetry install

ingest:
	poetry run ingest --reset

api:
	poetry run uvicorn legal_document_qa.main:app --reload --host 0.0.0.0 --port 8000

test:
	poetry run pytest -vv

lint:
	poetry run ruff check .

format:
	poetry run ruff format .

typecheck:
	poetry run mypy src

poetry-check:
	poetry check

diff-check:
	git diff --check

check: test lint typecheck poetry-check diff-check
