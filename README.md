# Doc RAG — Production-Grade RAG Pipeline

> **Retrieval-Augmented Generation** powered by **BGE-M3 hybrid search**, **Qdrant**, and **Google Gemini** — with a full async REST API, background ingestion queue, and a streaming chat UI.

---

## ✨ Key Features

| Feature | Detail |
|---|---|
| **Hybrid Search** | BGE-M3 produces dense + sparse vectors in a single forward pass; Qdrant fuses them with RRF |
| **Cross-Encoder Reranking** | `bge-reranker-base` (or `v2-m3`) re-scores top-k candidates for precision |
| **Streaming LLM** | Google Gemini via LangChain — blocking and SSE streaming modes |
| **Async Background Jobs** | File uploads are immediately queued via ARQ + Redis; polling endpoint tracks progress |
| **Multi-Project** | Each ingest call is namespaced by `project_id` — one collection, many projects |
| **Chat UI** | Zero-dependency `ui.html` served at `/` — dark-mode streaming chat interface |
| **Semantic Small-to-Big Retrieval** | Search compact semantic children, rerank them, then send their larger parent passages to Gemini |
| **CPU-Ready Containers** | Docker uses pinned CPU-only PyTorch wheels; local CUDA execution remains configurable |

---

## 🏗️ Architecture

```
User Query
    │
    ▼
┌─────────────────────────────────────┐
│  FastAPI  (/query or /query/stream) │
└───────────────┬─────────────────────┘
                │
                ▼
     ┌──────────────────────┐
     │  BGE-M3 Embed Query  │  ← dense (1024-dim) + sparse (lexical weights)
     └──────────┬───────────┘
                │
                ▼
     ┌──────────────────────┐
     │  Qdrant Hybrid Search│  ← Prefetch dense + sparse → RRF fusion → top-k
     └──────────┬───────────┘
                │
                ▼
     ┌──────────────────────┐
     │  BGE Reranker        │  ← CrossEncoder (query, passage) → top-n
     └──────────┬───────────┘
                │
                ▼
     ┌──────────────────────┐
     │  Google Gemini LLM   │  ← Context + conversation history → answer
     └──────────┬───────────┘
                │
                ▼
     Answer + Source Citations
```

**Ingestion flow** (background):

```
File Upload / URL
    │
    ▼
ARQ Job (Redis-backed)
    │
    ▼
Load (PDF/DOCX/MD/TXT/URL) → Semantic children + parent passages → BGE-M3 child embed → Qdrant + PostgreSQL
```

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| **Embeddings** | [`BAAI/bge-m3`](https://huggingface.co/BAAI/bge-m3) via FlagEmbedding |
| **Reranker** | [`BAAI/bge-reranker-base`](https://huggingface.co/BAAI/bge-reranker-base) via sentence-transformers |
| **Vector DB** | [Qdrant](https://qdrant.tech/) — hybrid search + payload filtering |
| **LLM** | [Google Gemini](https://ai.google.dev/) via `langchain-google-genai` |
| **API** | [FastAPI](https://fastapi.tiangolo.com/) + [Uvicorn](https://www.uvicorn.org/) |
| **Task Queue** | [ARQ](https://arq-docs.helpmanual.io/) (async Redis queue) + Redis 7 |
| **Document Loading** | Direct pypdf, python-docx, text, requests, and BeautifulSoup integrations |
| **Chunking** | BGE-M3 semantic boundaries with token-bounded child and parent passages |
| **Config** | Pydantic `BaseSettings` — all settings from `.env` |

---

## 📋 Prerequisites

- **Python 3.10+**
- **Docker Desktop** (for Qdrant + Redis)
- **NVIDIA GPU** with CUDA is optional for non-Docker/local execution; the production image is CPU-only
- **Google Gemini API key** — get one free at [aistudio.google.com](https://aistudio.google.com)

---

## 🚀 Quick Start

### 1. Clone & Install

```bash
git clone <repo-url>
cd doc_rag

# Create a virtual environment (recommended)
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS/Linux

# Install locked dependencies (Windows)
pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-windows.lock
# Linux/Docker uses requirements.lock
# Other platforms can resolve from requirements.txt
```

### 2. Configure Environment

```bash
# Copy the template and fill in your values
copy .env.example .env       # Windows
# cp .env.example .env       # macOS/Linux
```

Open `.env` and set at minimum:

```env
GOOGLE_API_KEY=your_actual_api_key_here
```

Generate strong local JWT, PostgreSQL, Redis, and Qdrant credentials without
printing them to the terminal:

```bash
python scripts/bootstrap_secrets.py
```

See the [Configuration](#-configuration) section for all available variables.

### 3. Start the Docker Stack

```bash
docker compose up -d --build
```

Compose runs migrations and model-cache initialization before starting the API
and worker. Check readiness with:

```bash
docker compose ps
curl http://localhost:8000/ready
```

The Compose stack already starts both the API and ARQ worker. For local
development outside Docker, run `python -m arq src.worker.WorkerSettings` and
`python main.py` in separate terminals.

> **Note**: First deployment downloads several gigabytes of model weights. API readiness remains 503 until CPU model warm-up completes; subsequent starts reuse the named model-cache volume.

### 4. Ingest Documents

**Via the chat UI** (drag-and-drop):
- Open http://localhost:8000 and use the file upload button.

**Via CLI**:
```bash
# Single file
python scripts/ingest.py --docs ./data/report.pdf

# Multiple sources (files, directories, URLs)
python scripts/ingest.py --docs ./data/ https://example.com/docs

# Replace documents in the default user/project and re-ingest
python scripts/ingest.py --docs ./data/ --reset
```

**Via API**:
```bash
# Upload a file (returns job_id immediately)
curl -X POST http://localhost:8000/ingest/files \
  -H "Authorization: Bearer <access_token>" \
  -F "files=@./data/report.pdf" \
  -F "project_id=my_project"

# Poll for completion
curl -H "Authorization: Bearer <access_token>" \
  http://localhost:8000/ingest/status/<job_id>
```

### 5. Query

**Via the chat UI**:
- Type your question in the chat interface at http://localhost:8000.

**Via CLI**:
```bash
python scripts/query.py "What is the main topic of the documents?"
python scripts/query.py "Explain the methodology" --stream
python scripts/query.py "Summarize key findings" --show-chunks --top-k 20 --top-n 3
```

**Via API**:
```bash
# Blocking query
curl -X POST http://localhost:8000/query \
  -H "Authorization: Bearer <access_token>" \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the main conclusion?", "project_id": "default"}'

# Streaming query (SSE)
curl -N -X POST http://localhost:8000/query/stream \
  -H "Authorization: Bearer <access_token>" \
  -H "Content-Type: application/json" \
  -d '{"question": "Summarize the document", "project_id": "default"}'
```

---

## 📡 API Reference

All document, project, ingestion-status, and query endpoints require
`Authorization: Bearer <access_token>`. Register with `/auth/register` and obtain
a token from `/auth/login` (JSON) or `/auth/token` (OAuth2 form).

Users can register directly with `/auth/register`. Browser access tokens are
short-lived and remain in memory; a secure, rotating refresh cookie restores
the session after a page reload.

### System

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Chat UI (served from `ui.html`) |
| `GET` | `/health` | Status — Qdrant + Redis + PostgreSQL + AI models |
| `GET` | `/ready` | Readiness check; returns 503 until all dependencies are ready |
| `GET` | `/docs` | Swagger interactive API docs (disabled in production) |

### Projects

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/projects` | List projects owned by the authenticated user |
| `POST` | `/projects` | Create an owned project; duplicate keys return 409 |
| `DELETE` | `/projects/{project_id}` | Delete an owned project and its vectors |

### Collection Management

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/collection` | Qdrant collection stats (point count, status) |
| `GET` | `/documents` | List all projects and their ingested files |
| `GET` | `/documents/content` | Get reconstructed text of a specific file |
| `DELETE` | `/collection/reset` | Delete only the authenticated user's documents |
| `DELETE` | `/collection/delete_file` | Delete a specific file from a project |

### Ingestion

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/ingest/files` | Upload files (PDF, DOCX, MD, TXT) — async job |
| `POST` | `/ingest/urls` | Ingest validated public HTTP(S) URLs — async job |
| `GET` | `/ingest/status/{job_id}` | Poll job status: `queued \| running \| complete \| failed` |

### Query

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/query` | Blocking question → answer + sources + chunks |
| `POST` | `/query/stream` | Streaming SSE question → token-by-token answer |

#### Query request body

```json
{
  "question": "What is the document about?",
  "project_id": "default",
  "top_k": 10,
  "top_n": 5,
  "conversation_history": [
    {"role": "user", "content": "Previous question"},
    {"role": "assistant", "content": "Previous answer"}
  ]
}
```

---

## ⚙️ Configuration

All settings are loaded from `.env` via Pydantic `BaseSettings`. Copy `.env.example` to get started.

| Variable | Default | Description |
|---|---|---|
| `GOOGLE_API_KEY` | **required** | Google Gemini API key |
| `GEMINI_MODEL` | `gemini-2.5-flash` | Gemini model name; set explicitly for your deployment |
| `QDRANT_URL` | `http://localhost:6333` | Qdrant REST endpoint |
| `QDRANT_COLLECTION` | `doc_rag` | Qdrant collection name |
| `QDRANT_API_KEY` | _(blank)_ | API key for Qdrant Cloud (leave empty for local) |
| `QDRANT_PREFER_GRPC` | `true` | Use gRPC for faster upserts |
| `BGE_MODEL_NAME` | `BAAI/bge-m3` | HuggingFace embedding model |
| `BGE_RERANKER_NAME` | `BAAI/bge-reranker-base` | HuggingFace reranker model (`bge-reranker-v2-m3` for best quality) |
| `EMBEDDING_DEVICE` | `cuda` | `cuda` or `cpu` |
| `EMBEDDING_FP16` | `true` | Use FP16 on GPU (faster, less VRAM) |
| `EMBEDDING_BATCH_SIZE` | `32` | Batch size for embedding during ingestion |
| `RETRIEVAL_TOP_K` | `10` | Hybrid search candidate count |
| `RERANK_TOP_N` | `5` | Chunks passed to LLM after reranking |
| `CHUNK_SIZE` | `384` | Maximum **tokens** in indexed semantic child chunks |
| `SEMANTIC_CHUNK_MIN_TOKENS` | `128` | Minimum child size before a semantic boundary can split it |
| `SEMANTIC_BREAKPOINT_PERCENTILE` | `90` | Adjacent-sentence distance percentile used as a semantic breakpoint |
| `PARENT_CHUNK_SIZE` | `1536` | Maximum tokens in a retrieved parent passage |
| `CHUNK_OVERLAP` | `46` | 12% continuity overlap between semantic child chunks |
| `PARENT_CHUNK_OVERLAP` | `184` | 12% token overlap between parent passages |
| `PARENT_RETRIEVAL_TOP_N` | `4` | Maximum distinct parent passages used as evidence |
| `LLM_MAX_OUTPUT_TOKENS` | `4096` | Per-call Gemini output limit (128–8192) |
| `LLM_MAX_CONTINUATIONS` | `2` | Automatic follow-up calls after a `MAX_TOKENS` response (0–4) |
| `LLM_EVIDENCE_MAX_CONTEXT_CHARS` | `24000` | Focused evidence budget before the hard LLM context limit |
| `API_HOST` | `0.0.0.0` | FastAPI bind host |
| `API_PORT` | `8000` | FastAPI bind port |
| `API_RELOAD` | `true` | Uvicorn hot reload (disable in production) |
| `API_DOCS_ENABLED` | `true` | Expose OpenAPI/Swagger; disabled in Docker production mode |
| `UPLOAD_TMP_ROOT` | `./data/uploads` | Shared API/worker upload staging root |
| `REDIS_URL` | `redis://localhost:6379` | Authenticated Redis connection URL for ARQ |
| `INGESTION_JOB_TIMEOUT_SECONDS` | `900` | Maximum seconds for one background ingestion job |

### Tuning Tips

- **Speed vs. quality**: `bge-reranker-base` (110M params) is ~5× faster than `bge-reranker-v2-m3` (568M params) with minimal quality loss.
- **RETRIEVAL_TOP_K**: Smaller = faster reranking. 10–20 is a good balance; 50+ for highest recall.
- **CHUNK_SIZE**: 256–512 tokens is the BGE-M3 sweet spot for child retrieval. Parent passages preserve broader context without making the vector index less precise.
- **Lost in the Middle**: The pipeline caps evidence at four parent passages and places the top reranked passages at opposite prompt edges, where long-context models attend most reliably.
- **GPU VRAM**: BGE-M3 (FP16) ≈ 2.5 GB; bge-reranker-base ≈ 0.5 GB. Total ≈ 3 GB minimum.

---

## 📁 Project Structure

```
doc_rag/
├── main.py                         # API server entry point (uvicorn)
├── docker-compose.yml              # Qdrant + Redis local services
├── requirements.txt                # Python dependencies
├── .env.example                    # Environment variable template
│
├── src/
│   ├── config.py                   # Pydantic BaseSettings (reads .env)
│   ├── rag_pipeline.py             # Full query flow: retrieve → rerank → generate
│   ├── worker.py                   # ARQ background worker for ingestion jobs
│   │
│   ├── embeddings/
│   │   └── bge_m3.py               # BGE-M3 wrapper — dense + sparse in one call
│   │
│   ├── vectorstore/
│   │   └── qdrant_store.py         # Qdrant client — hybrid search, upsert, delete
│   │
│   ├── ingestion/
│   │   ├── loader.py               # Multi-format loaders (PDF, DOCX, MD, TXT, URL)
│   │   ├── chunker.py              # Token-aware recursive chunking
│   │   └── pipeline.py             # Ingestion orchestrator: load→chunk→embed→upsert
│   │
│   ├── retrieval/
│   │   ├── retriever.py            # HybridRetriever — embeds query, calls Qdrant
│   │   └── reranker.py             # BGEReranker — CrossEncoder re-scoring
│   │
│   ├── generation/
│   │   └── llm.py                  # GeminiLLM — prompt building, generate, stream
│   │
│   └── api/
│       ├── app.py                  # FastAPI application, all endpoints, lifespan
│       └── models.py               # Pydantic request/response schemas
│
├── scripts/
│   ├── ingest.py                   # CLI: ingest documents directly (bypasses API)
│   ├── query.py                    # CLI: query the RAG pipeline directly
│   └── profile_pipeline.py         # Latency profiling — benchmark each stage
│
├── data/                           # Place your documents here (gitignored)
└── backups/                        # Exported database snapshots (gitignored)
```

---

## 🔄 Supported Document Formats

| Format | Extension(s) | Loader |
|---|---|---|
| PDF | `.pdf` | pypdf |
| Word | `.docx` | python-docx |
| Markdown | `.md`, `.markdown` | Safe text decoder |
| Plain text | `.txt`, `.text` | Safe text decoder |
| Web pages | `http://`, `https://` | requests + BeautifulSoup with SSRF/size/timeout controls |
| Directory | (any path) | Recursive glob over all above |

---

## 🐳 Docker Services

The base Compose stack defines eight services:

| Service | Port | Purpose |
|---|---|---|
| `qdrant` | `6333` (REST), `6334` (gRPC) | Vector database — stores embeddings and metadata |
| `redis` | `6379` | Task queue broker for ARQ background jobs |
| `postgres` | `5432` | Users, projects, and ownership metadata |
| `migrate` | internal, one-shot | Applies Alembic migrations before application startup |
| `models` | internal, one-shot | Pre-fetches BGE embedding/reranker model files |
| `uploads-init` | internal, one-shot | Applies least-privilege ownership to the shared upload volume |
| `api` | `8000` | FastAPI, UI, retrieval, reranking, and generation |
| `worker` | internal | ARQ document ingestion worker |

Qdrant, Redis, PostgreSQL, model cache, and upload staging use named Docker
volumes. Uploads are shared only between API and worker and are removed after
job completion.

```bash
docker compose up -d --build  # Build and start
docker compose down       # Stop
docker compose down -v    # Stop + delete volumes (⚠️ erases all data)
```

For an internet-facing deployment, set `APP_DOMAIN` and use the Caddy overlay:

```bash
docker compose -f docker-compose.yml -f docker-compose.production.yml up -d
```

### Backup and Restore

```bash
# PostgreSQL dump + Qdrant snapshot with SHA-256 checksums
python scripts/backup_stack.py

# Dry-run, then restore into a new collection
python scripts/restore_qdrant_snapshot.py backups/<timestamp>/<snapshot> --collection restore_test
python scripts/restore_qdrant_snapshot.py backups/<timestamp>/<snapshot> --collection restore_test --apply
```

---

## 🧑‍💻 Development

Install development tools and run the verification suite:

```bash
pip install -r requirements-dev.txt
pytest
ruff check src tests scripts main.py alembic
```

Benchmark-only dependencies live in `requirements-eval.txt`.

### Running without Docker (CPU-only, no background worker)

If you just want to test without Docker, you can run ingestion synchronously via the CLI:

```bash
# Requires Qdrant running (even locally without Docker: https://qdrant.tech/documentation/quick-start/)
python scripts/ingest.py --docs ./data/sample.pdf
python scripts/query.py "What does this document say?"
```

### Profiling Pipeline Latency

```bash
python scripts/profile_pipeline.py
```

Outputs per-stage timing: embedding, hybrid search, reranking, and LLM generation.

### Environment Variables Priority

Pydantic `BaseSettings` reads values in this order (highest priority first):
1. Actual environment variables
2. `.env` file
3. Field defaults in `src/config.py`

---

## 🔒 Security Notes

- **Never commit `.env`** — it contains your `GOOGLE_API_KEY`. It is gitignored by default.
- Set `API_RELOAD=false` in production.
- Set `ENVIRONMENT=production`, configure a random `JWT_SECRET_KEY`, and set explicit `CORS_ORIGINS`.
- Run `scripts/bootstrap_secrets.py`; production rejects unauthenticated Redis/Qdrant and default database credentials.
- Use `docker-compose.production.yml` so only Caddy publishes host ports and terminates TLS.
- Public URL ingestion rejects private, loopback, link-local, and reserved targets by default.
- Uploaded files are extension, size, and count constrained through environment settings.
- Use `QDRANT_API_KEY` when deploying Qdrant Cloud.
- Production registration, login, queries, and ingestion are Redis rate-limited.
  The production overlay trusts forwarded client IPs only because it removes the
  API host port and exposes Caddy as the sole public proxy.
- Follow [the production runbook](docs/production-runbook.md) for VPS setup,
  encrypted S3-compatible backups, restore drills, monitoring, and rollback.

---

## 📜 License

MIT — see `LICENSE` for details.
