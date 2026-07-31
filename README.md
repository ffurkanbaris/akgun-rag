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
| **Token-Based Chunking** | Chunk sizes are measured in BGE-M3 tokens, not characters — accurate for all languages |
| **GPU Accelerated** | FP16 + CUDA throughout (BGEM3, reranker); graceful CPU fallback |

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
Load (PDF/DOCX/MD/TXT/URL) → Chunk (token-aware) → BGE-M3 Embed → Qdrant Upsert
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
| **Document Loading** | LangChain Community loaders (PyPDF, Docx2txt, WebBaseLoader, Unstructured) |
| **Chunking** | LangChain `RecursiveCharacterTextSplitter` with token-based length function |
| **Config** | Pydantic `BaseSettings` — all settings from `.env` |

---

## 📋 Prerequisites

- **Python 3.10+**
- **Docker Desktop** (for Qdrant + Redis)
- **NVIDIA GPU** with CUDA (recommended; CPU fallback available but slow)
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

# Install all dependencies
pip install -r requirements.txt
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

See the [Configuration](#-configuration) section for all available variables.

### 3. Start Infrastructure (Qdrant + Redis)

```bash
docker compose up -d
```

- **Qdrant Dashboard**: http://localhost:6333/dashboard
- **Redis**: localhost:6379

### 4. Start the ARQ Worker (Background Ingestion)

Open a **second terminal**:

```bash
python -m arq src.worker.WorkerSettings
```

The worker loads BGE-M3 once and processes all ingestion jobs from Redis.

### 5. Start the API Server

```bash
python main.py
# → API:   http://localhost:8000
# → UI:    http://localhost:8000          (chat interface)
# → Docs:  http://localhost:8000/docs     (Swagger UI)
# → Redoc: http://localhost:8000/redoc
```

> **Note**: On first startup, the server warms up BGE-M3 and the reranker by running dummy inference to preload GPU VRAM. This takes ~30–90 seconds — subsequent requests are fast.

### 6. Ingest Documents

**Via the chat UI** (drag-and-drop):
- Open http://localhost:8000 and use the file upload button.

**Via CLI**:
```bash
# Single file
python scripts/ingest.py --docs ./data/report.pdf

# Multiple sources (files, directories, URLs)
python scripts/ingest.py --docs ./data/ https://example.com/docs

# Reset collection and re-ingest everything
python scripts/ingest.py --docs ./data/ --reset
```

**Via API**:
```bash
# Upload a file (returns job_id immediately)
curl -X POST http://localhost:8000/ingest/files \
  -F "files=@./data/report.pdf" \
  -F "project_id=my_project"

# Poll for completion
curl http://localhost:8000/ingest/status/<job_id>
```

### 7. Query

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
  -H "Content-Type: application/json" \
  -d '{"question": "What is the main conclusion?", "project_id": "default"}'

# Streaming query (SSE)
curl -N -X POST http://localhost:8000/query/stream \
  -H "Content-Type: application/json" \
  -d '{"question": "Summarize the document", "project_id": "default"}'
```

---

## 📡 API Reference

### System

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Chat UI (served from `ui.html`) |
| `GET` | `/health` | Health check — Qdrant + Redis connectivity |
| `GET` | `/docs` | Swagger interactive API docs |

### Collection Management

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/collection` | Qdrant collection stats (point count, status) |
| `GET` | `/documents` | List all projects and their ingested files |
| `GET` | `/documents/content` | Get reconstructed text of a specific file |
| `DELETE` | `/collection/reset` | ⚠️ Drop and recreate the entire collection |
| `DELETE` | `/collection/delete_file` | Delete a specific file from a project |

### Ingestion

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/ingest/files` | Upload files (PDF, DOCX, MD, TXT) — async job |
| `POST` | `/ingest/urls` | Ingest from URLs or local paths — async job |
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
| `GEMINI_MODEL` | `gemini-2.5-flash` | Gemini model name (`gemini-1.5-pro`, `gemini-2.0-flash`, etc.) |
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
| `CHUNK_SIZE` | `384` | **Tokens** per chunk (BGE-M3 tokenizer) |
| `CHUNK_OVERLAP` | `32` | **Token** overlap between chunks |
| `API_HOST` | `0.0.0.0` | FastAPI bind host |
| `API_PORT` | `8000` | FastAPI bind port |
| `API_RELOAD` | `true` | Uvicorn hot reload (disable in production) |
| `REDIS_URL` | `redis://localhost:6379` | Redis connection URL for ARQ |

### Tuning Tips

- **Speed vs. quality**: `bge-reranker-base` (110M params) is ~5× faster than `bge-reranker-v2-m3` (568M params) with minimal quality loss.
- **RETRIEVAL_TOP_K**: Smaller = faster reranking. 10–20 is a good balance; 50+ for highest recall.
- **CHUNK_SIZE**: 256–512 tokens is the BGE-M3 sweet spot for retrieval. Larger chunks may hurt precision.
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
└── qdrant_storage/                 # Qdrant persistence volume (gitignored)
```

---

## 🔄 Supported Document Formats

| Format | Extension(s) | Loader |
|---|---|---|
| PDF | `.pdf` | PyPDFLoader (LangChain) |
| Word | `.docx`, `.doc` | Docx2txtLoader |
| Markdown | `.md`, `.markdown` | UnstructuredMarkdownLoader |
| Plain text | `.txt`, `.text` | TextLoader |
| Web pages | `http://`, `https://` | WebBaseLoader (BeautifulSoup) |
| Directory | (any path) | Recursive glob over all above |

---

## 🐳 Docker Services

The `docker-compose.yml` starts two services:

| Service | Port | Purpose |
|---|---|---|
| `qdrant` | `6333` (REST), `6334` (gRPC) | Vector database — stores embeddings and metadata |
| `redis` | `6379` | Task queue broker for ARQ background jobs |

Qdrant data is persisted to `./qdrant_storage/`. Redis data is persisted to a named volume (`redis_data`).

```bash
docker compose up -d      # Start
docker compose down       # Stop
docker compose down -v    # Stop + delete volumes (⚠️ erases all data)
```

---

## 🧑‍💻 Development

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
- For public deployments, restrict CORS origins in `src/api/app.py` (currently set to `["*"]`).
- Use `QDRANT_API_KEY` when deploying Qdrant Cloud.

---

## 📜 License

MIT — see `LICENSE` for details.
