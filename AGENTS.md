# Repository Guidelines

## Architecture

This is a FastAPI document-RAG service. `main.py` starts `src.api.app`; routes and Pydantic schemas belong in `src/api/`, authentication in `src/auth/`, and async SQLAlchemy models/access in `src/db/`. The query path is `rag_pipeline.py` → retrieval/reranking → Gemini generation. Ingestion follows loader → chunker → embedder → Qdrant (`src/ingestion/`, `embeddings/`, `vectorstore/`).

Uploads are queued through Redis to the ARQ worker in `src/worker.py`; the API must not perform long-running ingestion. PostgreSQL stores users, projects, sources, and history; Qdrant stores vectors; Redis holds jobs and rate-limit state. Schema changes require an Alembic migration in `alembic/versions/`. `ui.html` and `static/` are the browser UI; tests reside in `tests/`.

## Development Commands

- `pip install -r requirements-dev.txt` installs project, test, and lint dependencies.
- `docker compose up -d --build` starts PostgreSQL, Redis, Qdrant, applies migrations, warms models, and runs API/worker.
- `python main.py` starts the API outside Docker. Also run `python -m arq src.worker.WorkerSettings` when testing queued ingestion.
- `alembic upgrade head` applies outstanding migrations against the configured database.

Copy `.env.example` to `.env` and generate local secrets with `python scripts/bootstrap_secrets.py` before starting services.

## Tests and Lint

- `python -m pytest -p no:cacheprovider` runs the CI-equivalent suite.
- `python -m pytest tests/test_rag_pipeline.py` runs a focused module while iterating.
- `python -m ruff check src tests scripts main.py alembic` enforces the required E, F, and import-order rules.

Add or update a `tests/test_<area>.py` regression test for every behavior change. Mock external services unless the behavior specifically requires the Compose stack.

## Coding Conventions

Use Python 3.12, four-space indentation, and type annotations for public interfaces. Name modules, functions, and variables with `snake_case`; classes with `PascalCase`; constants with `UPPER_SNAKE_CASE`. Ruff permits 120-character lines. Keep API handlers orchestration-focused; put persistence, ingestion, retrieval, and model logic in their existing packages.

## Important Constraints

Preserve project ownership checks, rate limits, upload/URL validation, and safe temporary-directory handling. Never expose secrets or commit `.env`, user documents (`data/`), backups, Qdrant storage, caches, or generated model assets. Do not change vector metadata or database schemas without compatible migrations and tests. Run lint and tests before review; CI also audits dependencies and scans for secrets and high/critical vulnerabilities.
