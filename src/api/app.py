"""
FastAPI Application
===================
Endpoints:
  GET  /health             — Health check (Qdrant + Redis connectivity)
  GET  /collection         — Qdrant collection info (point count, status)
  POST /ingest/files       — Upload files (PDF, DOCX, MD, TXT) for ingestion
  POST /ingest/urls        — Ingest from web URLs or local paths
  GET  /ingest/status/{id} — Poll an ingestion job (queued|running|complete|failed)
  POST /query              — Ask a question (blocking)
  POST /query/stream       — Ask a question (streaming SSE response)
  DELETE /collection/reset — Drop and recreate the collection

Run with:
  uvicorn src.api.app:app --host 0.0.0.0 --port 8000 --reload
"""

from __future__ import annotations

import json
import shutil
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional
from uuid import uuid4

from arq import create_pool
from arq.connections import RedisSettings
from arq.jobs import Job, JobStatus
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from loguru import logger

from src.api.models import (
    ChunkResult,
    CollectionInfoResponse,
    HealthResponse,
    IngestResponse,
    IngestURLsRequest,
    QueryRequest,
    QueryResponse,
)
from src.config import get_settings
from src.rag_pipeline import RAGPipeline
from src.vectorstore.qdrant_store import QdrantStore

# ── Settings ───────────────────────────────────────────────────────────────────

settings = get_settings()

# ── Lifespan (startup / shutdown) ─────────────────────────────────────────────

_arq_pool = None   # shared ArqRedis connection pool
_rag_pipeline: RAGPipeline | None = None
_qdrant_store: QdrantStore | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Startup: open ARQ Redis pool + warm up GPU models (BGE-M3 + reranker).
    Shutdown: close the ARQ pool cleanly.

    IMPORTANT: RAGPipeline.__init__ only creates Python objects — model weights
    are lazy-loaded on the first inference call. A real warmup cycle (dummy
    embed + rerank) must run at startup to load all weights into GPU VRAM,
    otherwise the first user request hangs for 70+ seconds.
    """
    import asyncio

    global _arq_pool

    # 1. Connect to Redis
    logger.info(f"Connecting to Redis at {settings.redis_url} ...")
    _arq_pool = await create_pool(RedisSettings.from_dsn(settings.redis_url))
    logger.info("ARQ pool ready.")

    # 2. Warm up GPU models — run dummy inference to force weight loading
    def _warmup():
        logger.info("Warming up BGE-M3 (loading weights into VRAM)...")
        pipeline = get_rag_pipeline()
        # Dummy embed — forces BGE-M3 weights to load + CUDA kernels to compile
        pipeline._retriever._embedder.embed_query("warmup")
        logger.info("BGE-M3 warm.")
        # Dummy rerank — forces cross-encoder weights to load
        pipeline._reranker.rerank(
            query="warmup",
            candidates=[{"text": "warmup passage", "score": 0.0}],
            top_n=1,
        )
        logger.info("Reranker warm.")
        logger.info("All models in VRAM. Server fully warm — ready for requests.")

    loop = asyncio.get_event_loop()
    await loop.run_in_executor(None, _warmup)

    yield

    logger.info("Closing ARQ pool...")
    await _arq_pool.close()


# ── App Initialization ─────────────────────────────────────────────────────────

app = FastAPI(
    title="Doc RAG API",
    description=(
        "Production-grade RAG pipeline powered by BGE-M3 embeddings, "
        "Qdrant hybrid search, and Google Gemini."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Shared Instances (lazy-loaded) ────────────────────────────────────────────


def get_rag_pipeline() -> RAGPipeline:
    global _rag_pipeline
    if _rag_pipeline is None:
        _rag_pipeline = RAGPipeline(settings)
    return _rag_pipeline


def get_store() -> QdrantStore:
    global _qdrant_store
    if _qdrant_store is None:
        _qdrant_store = QdrantStore(settings)
    return _qdrant_store


def _get_arq_pool():
    if _arq_pool is None:
        raise HTTPException(
            status_code=503,
            detail="ARQ pool not initialised. Is Redis running?",
        )
    return _arq_pool


# ── Helper: map ARQ JobStatus → friendly string ───────────────────────────────

_STATUS_MAP = {
    JobStatus.queued:     "queued",
    JobStatus.in_progress: "running",
    JobStatus.complete:   "complete",
    JobStatus.not_found:  "not_found",
    JobStatus.deferred:   "queued",
}


async def _job_response(job: Job) -> Dict[str, Any]:
    """Fetch ARQ job state and return a clean dict for the API."""
    status = await job.status()
    friendly = _STATUS_MAP.get(status, str(status))

    response: Dict[str, Any] = {"job_id": job.job_id, "status": friendly}

    if status == JobStatus.complete:
        info = await job.result_info()
        if info is not None:
            if info.success:
                response["result"] = info.result
            else:
                response["status"] = "failed"
                response["error"] = str(info.result)

    return response


# ── UI ────────────────────────────────────────────────────────────────────────

_UI_PATH = Path(__file__).resolve().parent.parent.parent / "ui.html"


@app.get("/", include_in_schema=False)
def serve_ui():
    """Serve the chat UI at http://localhost:8000"""
    if _UI_PATH.exists():
        return FileResponse(_UI_PATH, media_type="text/html")
    return {"message": "UI not found. Open ui.html directly in your browser."}


# ── Health ─────────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    """Check that the API, Qdrant, and Redis are reachable."""
    # Qdrant
    try:
        get_store().client.get_collections()
        qdrant_status = "ok"
    except Exception as exc:
        logger.error(f"Qdrant health check failed: {exc}")
        qdrant_status = f"error: {exc}"

    # Redis / ARQ
    try:
        pool = _get_arq_pool()
        await pool.ping()
        redis_status = "ok"
    except Exception as exc:
        logger.error(f"Redis health check failed: {exc}")
        redis_status = f"error: {exc}"

    overall = "ok" if qdrant_status == "ok" and redis_status == "ok" else "degraded"
    return HealthResponse(status=overall, qdrant=qdrant_status, redis=redis_status)


# ── Collection Info ────────────────────────────────────────────────────────────

@app.get("/collection", response_model=CollectionInfoResponse, tags=["Collection"])
def get_collection_info():
    """Return Qdrant collection metadata (point count, vector count, status)."""
    try:
        info = get_store().collection_info()
        return CollectionInfoResponse(**info)
    except Exception as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.get("/documents", tags=["Collection"])
def list_documents():
    """
    Return a list of unique projects and their source documents.
    Groups chunks by project_id and file_name.
    """
    store = get_store()
    try:
        from collections import defaultdict

        # project_id -> { "file_name": chunk_count }
        projects = defaultdict(lambda: defaultdict(int))
        offset = None
        while True:
            result = store.client.scroll(
                collection_name=store._collection,
                offset=offset,
                limit=100,
                with_payload=["source", "file_name", "project_id"],
                with_vectors=False,
            )
            points, next_offset = result
            for pt in points:
                payload = pt.payload or {}
                src = payload.get("source") or payload.get("file_name") or "unknown"
                proj = payload.get("project_id", "default")
                projects[proj][src] += 1

            if next_offset is None:
                break
            offset = next_offset

        output_projects = []
        for proj, files in projects.items():
            total_chunks = sum(files.values())
            file_list = [
                {"file_id": f, "file_name": f.replace("\\", "/").split("/")[-1], "chunks": c}
                for f, c in files.items()
            ]
            output_projects.append({
                "project_id": proj,
                "total_chunks": total_chunks,
                "files": file_list,
            })

        return {"projects": output_projects}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.delete("/collection/reset", tags=["Collection"])
def reset_collection():
    """
    Drop and recreate the Qdrant collection.
    ⚠️ This permanently deletes all indexed documents.
    """
    store = get_store()
    try:
        store.delete_collection()
        store.ensure_collection()
        return {"status": "ok", "message": f"Collection '{settings.qdrant_collection}' reset."}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.delete("/collection/delete_file", tags=["Collection"])
def delete_file(project_id: str = Query(...), file_id: str = Query(...)):
    """Delete a specific file from a project."""
    store = get_store()
    try:
        store.delete_by_source(project_id, file_id)
        return {"status": "ok", "message": f"File '{file_id}' deleted from project '{project_id}'."}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/documents/content", tags=["System"])
def get_document_content(project_id: str = Query(...), file_id: str = Query(...)):
    """Get the reconstructed text content of a specific file."""
    store = get_store()
    try:
        content = store.get_source_content(project_id, file_id)
        return {"project_id": project_id, "file_id": file_id, "content": content}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


# ── Ingestion ──────────────────────────────────────────────────────────────────

@app.post("/ingest/files", tags=["Ingestion"])
async def ingest_files(
    files: List[UploadFile] = File(...),
    project_id: str = Form(default="default"),
    reset_collection: bool = Query(default=False),
):
    """
    Upload files and enqueue ingestion as a Redis-backed background job.
    Returns immediately with a job_id — poll /ingest/status/{job_id} for progress.
    """
    pool = _get_arq_pool()
    tmp_dir = Path(tempfile.mkdtemp())
    saved_paths: List[str] = []

    for upload in files:
        dest = tmp_dir / (upload.filename or "document")
        with dest.open("wb") as f:
            shutil.copyfileobj(upload.file, f)
        saved_paths.append(str(dest))
        logger.info(f"Saved upload: {dest}")

    file_names = [p.replace("\\", "/").split("/")[-1] for p in saved_paths]

    job = await pool.enqueue_job(
        "run_ingestion",
        str(uuid4())[:8],          # job_id (for logging inside worker)
        project_id,
        saved_paths,
        reset_collection,
        str(tmp_dir),              # worker will clean up after itself
    )

    logger.info(f"Enqueued ingestion job {job.job_id} for {file_names}")
    return {"job_id": job.job_id, "status": "queued", "files": file_names}


@app.post("/ingest/urls", tags=["Ingestion"])
async def ingest_urls(request: IngestURLsRequest):
    """
    Ingest from URLs / local paths as a Redis-backed background job.
    Returns immediately with a job_id — poll /ingest/status/{job_id} for progress.
    """
    pool = _get_arq_pool()

    job = await pool.enqueue_job(
        "run_ingestion",
        str(uuid4())[:8],          # job_id (for logging inside worker)
        request.project_id,
        request.urls,
        request.reset_collection,
        None,                      # no tmp_dir for URLs
    )

    logger.info(f"Enqueued URL ingestion job {job.job_id}: {request.urls}")
    return {"job_id": job.job_id, "status": "queued", "files": request.urls}


@app.get("/ingest/status/{job_id}", tags=["Ingestion"])
async def ingest_status(job_id: str):
    """
    Poll ingestion job status.
    status: queued | running | complete | failed | not_found
    """
    pool = _get_arq_pool()
    job = Job(job_id, pool)
    return await _job_response(job)


# ── Query ──────────────────────────────────────────────────────────────────────

@app.post("/query", response_model=QueryResponse, tags=["Query"])
async def query(request: QueryRequest):
    """
    Ask a question. Returns the generated answer with source citations.
    Runs the blocking RAG pipeline in a thread pool to keep the event loop free.
    """
    import asyncio
    try:
        pipeline = get_rag_pipeline()
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(
            None,
            lambda: pipeline.query(
                question=request.question,
                project_id=request.project_id,
                top_k=request.top_k,
                top_n=request.top_n,
                conversation_history=[t.dict() for t in (request.conversation_history or [])],
            )
        )

        chunks = [
            ChunkResult(
                text=c.get("text", ""),
                score=c.get("score", 0.0),
                rerank_score=c.get("rerank_score"),
                source=c.get("source"),
                chunk_id=c.get("chunk_id"),
                page=c.get("page"),
            )
            for c in result.get("chunks", [])
        ]

        return QueryResponse(
            question=result["question"],
            answer=result["answer"],
            sources=result["sources"],
            chunks=chunks,
        )

    except Exception as exc:
        logger.error(f"Query failed: {exc}")
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/query/stream", tags=["Query"])
def query_stream(request: QueryRequest):
    """
    Ask a question and receive a streaming text/event-stream response.
    Suitable for real-time UIs (chat interfaces, etc.).
    """
    pipeline = get_rag_pipeline()

    def event_generator():
        try:
            for item in pipeline.stream_query(
                question=request.question,
                project_id=request.project_id,
                top_k=request.top_k,
                top_n=request.top_n,
                conversation_history=[t.dict() for t in (request.conversation_history or [])],
            ):
                if item["type"] == "metadata":
                    item["chunks"] = [
                        ChunkResult(
                            text=c.get("text", ""),
                            score=c.get("score", 0.0),
                            rerank_score=c.get("rerank_score"),
                            source=c.get("source"),
                            chunk_id=c.get("chunk_id"),
                            page=c.get("page"),
                        ).dict()
                        for c in item["chunks"]
                    ]

                yield f"data: {json.dumps(item)}\n\n"

        except Exception as exc:
            logger.error(f"Stream query failed: {exc}")
            yield f"data: {json.dumps({'type': 'error', 'content': str(exc)})}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")
