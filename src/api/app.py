"""
FastAPI Application
===================
Endpoints:
  POST /auth/register      — Register a new user account
  POST /auth/login         — Login and get JWT access token
  GET  /auth/me            — Get current logged-in user profile
  GET  /health             — Health check (Qdrant + Redis + PostgreSQL connectivity)
  GET  /collection         — Qdrant collection info (point count, status)
  POST /ingest/files       — Upload files (PDF, DOCX, MD, TXT) for ingestion
  POST /ingest/urls        — Ingest from validated public web URLs
  GET  /ingest/status/{id} — Poll an ingestion job (queued|running|complete|failed)
  POST /query              — Ask a question (blocking)
  POST /query/stream       — Ask a question (streaming SSE response)
  DELETE /collection/reset — Delete the authenticated user's vectors

Run with:
  uvicorn src.api.app:app --host 0.0.0.0 --port 8000 --reload
"""

from __future__ import annotations

import json
import re
import shutil
import tempfile
import threading
import zipfile
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List
from uuid import UUID, uuid4

from arq import create_pool
from arq.connections import RedisSettings
from arq.jobs import Job, JobStatus
from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from loguru import logger
from qdrant_client import models as qdrant_models
from sqlalchemy import delete, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from src.api.models import (
    CapsuleCreate,
    CapsuleRename,
    CapsuleResponse,
    CapsuleSummaryResponse,
    ChunkResult,
    CollectionInfoResponse,
    ConversationMessageCreate,
    HealthResponse,
    IngestionProgress,
    IngestURLsRequest,
    ProjectCreate,
    ProjectResponse,
    QueryRequest,
    QueryResponse,
    SourceResponse,
    SourceURLsRequest,
)
from src.api.rate_limit import enforce_limit
from src.api.routers.auth import router as auth_router
from src.auth.dependencies import get_current_user
from src.config import get_settings
from src.db.models import ConversationMessage, ParentDocument, Project, Source, User
from src.db.projects import ensure_owned_project, get_owned_project
from src.db.session import AsyncSessionLocal, get_db
from src.rag_pipeline import RAGPipeline
from src.retrieval.parent_store import ParentDocumentStore
from src.vectorstore.qdrant_store import QdrantStore

# ── Settings ───────────────────────────────────────────────────────────────────

settings = get_settings()

# ── Lifespan (startup / shutdown) ─────────────────────────────────────────────

_arq_pool = None   # shared ArqRedis connection pool
_rag_pipeline: RAGPipeline | None = None
_qdrant_store: QdrantStore | None = None
_model_status = "warming"
_query_slots = threading.BoundedSemaphore(settings.max_concurrent_queries)


class QueryCapacityError(RuntimeError):
    """Raised when all model execution slots are busy."""


async def _require_owned_project(
    db: AsyncSession,
    *,
    owner_id: str,
    project_key: str,
) -> Project:
    project = await get_owned_project(db, owner_id=owner_id, project_key=project_key)
    if project is None:
        raise HTTPException(status_code=404, detail="Project not found")
    return project


def _source_response(source: Source, capsule_key: str) -> SourceResponse:
    return SourceResponse(
        id=source.id,
        capsule_id=capsule_key,
        source_type=source.source_type,
        display_name=source.display_name,
        original_uri=source.original_uri,
        status=source.status,
        error_message=source.error_message,
        chunk_count=source.chunk_count,
        created_at=source.created_at,
        updated_at=source.updated_at,
    )


async def _capsule_responses(db: AsyncSession, owner_id: str) -> list[CapsuleResponse]:
    projects = list((await db.execute(
        select(Project).where(Project.owner_id == owner_id, Project.deleted_at.is_(None)).order_by(Project.created_at)
    )).scalars())
    if not projects:
        return []
    project_by_id = {project.id: project for project in projects}
    sources = list((await db.execute(
        select(Source).where(Source.capsule_id.in_(project_by_id), Source.deleted_at.is_(None)).order_by(Source.created_at)
    )).scalars())
    sources_by_capsule: dict[str, list[Source]] = {project.id: [] for project in projects}
    for source in sources:
        sources_by_capsule[source.capsule_id].append(source)
    return [
        CapsuleResponse(
            id=project.id,
            capsule_id=project.project_key,
            name=project.name,
            source_count=len(sources_by_capsule[project.id]),
            ready_source_count=sum(
                source.status in {"ready", "partial"}
                for source in sources_by_capsule[project.id]
            ),
            sources=[_source_response(source, project.project_key) for source in sources_by_capsule[project.id]],
        )
        for project in projects
    ]


async def _selected_source_filter(
    db: AsyncSession,
    *,
    capsule: Project,
    selected_source_ids: list[UUID] | None,
) -> qdrant_models.Filter | None:
    if selected_source_ids is None:
        selected_sources = list((await db.execute(
            select(Source).where(
                Source.capsule_id == capsule.id,
                Source.deleted_at.is_(None),
                Source.status.in_({"ready", "partial"}),
            )
        )).scalars())
        selected_ids = [source.id for source in selected_sources]
    else:
        if not selected_source_ids:
            raise HTTPException(status_code=422, detail="Select at least one ready source before asking a question")
        selected_ids = [str(source_id) for source_id in selected_source_ids]
        selected_sources = list((await db.execute(
            select(Source).where(Source.capsule_id == capsule.id, Source.id.in_(selected_ids), Source.deleted_at.is_(None))
        )).scalars())
    if not selected_ids:
        raise HTTPException(status_code=422, detail="Select at least one ready source before asking a question")
    if len(selected_sources) != len(set(selected_ids)):
        raise HTTPException(status_code=404, detail="One or more selected sources were not found in this capsule")
    unavailable = [
        source.display_name
        for source in selected_sources
        if source.status not in {"ready", "partial"}
    ]
    if unavailable:
        raise HTTPException(
            status_code=409,
            detail=f"Selected sources are not ready: {', '.join(unavailable)}",
        )
    return qdrant_models.Filter(must=[
        qdrant_models.FieldCondition(
            key="source_id",
            match=qdrant_models.MatchAny(any=selected_ids),
        )
    ])


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Startup:
      1. Connect to Redis ARQ pool
      2. Warm up AI models (BGE-M3 + reranker) in background
    Shutdown:
      Close ARQ pool.
    """
    import asyncio

    global _arq_pool, _model_status

    # 1. Connect to Redis
    logger.info("Connecting to Redis...")
    _arq_pool = await create_pool(RedisSettings.from_dsn(settings.redis_url))
    app.state.redis = _arq_pool
    logger.info("ARQ pool ready.")

    # 2. Non-blocking background warmup task
    async def _async_warmup():
        global _model_status

        def _warmup():
            logger.info("Warming up BGE-M3 (loading weights into memory)...")
            pipeline = get_rag_pipeline()
            pipeline._retriever._embedder.embed_query("warmup")
            logger.info("BGE-M3 warm.")
            pipeline._reranker.rerank(
                query="warmup",
                candidates=[{"text": "warmup passage", "score": 0.0}],
                top_n=1,
            )
            logger.info("Reranker warm.")
            logger.info("All models loaded. Server fully warm — ready for requests.")

        try:
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(None, _warmup)
            _model_status = "ok"
        except Exception as exc:
            _model_status = "error"
            logger.error(f"Warmup task encounterd an error: {exc}")

    warmup_task = asyncio.create_task(_async_warmup())

    yield

    logger.info("Closing ARQ pool...")
    if not warmup_task.done():
        warmup_task.cancel()
    await _arq_pool.close()


# ── App Initialization ─────────────────────────────────────────────────────────

app = FastAPI(
    title="Doc RAG API",
    description=(
        "Production-grade RAG pipeline powered by BGE-M3 embeddings, "
        "Qdrant hybrid search, PostgreSQL user management, and Google Gemini."
    ),
    version="1.0.0",
    docs_url="/docs" if settings.api_docs_enabled else None,
    redoc_url="/redoc" if settings.api_docs_enabled else None,
    openapi_url="/openapi.json" if settings.api_docs_enabled else None,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def add_security_headers(request, call_next):
    response = await call_next(request)
    response.headers["X-Request-ID"] = request.headers.get("x-request-id", str(uuid4()))
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; script-src 'self'; "
        "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
        "font-src 'self' https://fonts.gstatic.com; "
        "img-src 'self' data:; "
        "connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'"
    )
    if settings.environment == "production":
        response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
    if request.url.path in {"/auth/login", "/auth/token", "/"}:
        response.headers["Cache-Control"] = "no-store"
        response.headers["Pragma"] = "no-cache"
    elif request.url.path.startswith("/static/"):
        # Assets are unversioned for now; revalidate them after deployments.
        response.headers["Cache-Control"] = "no-cache"
    return response

app.include_router(auth_router)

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
_JOB_PROGRESS_PREFIX = "doc-rag:ingestion-progress:"


async def _job_response(job: Job) -> Dict[str, Any]:
    """Fetch ARQ job state and return a clean dict for the API."""
    status = await job.status()
    friendly = _STATUS_MAP.get(status, str(status))

    response: Dict[str, Any] = {"job_id": job.job_id, "status": friendly}

    if status == JobStatus.complete:
        info = await job.result_info()
        if info is not None:
            if info.success:
                result = info.result
                response["result"] = result
                if isinstance(result, dict):
                    outcome = result.get("outcome")
                    if outcome in {"complete", "partial", "failed"}:
                        response["status"] = outcome
                    if outcome == "failed":
                        response["error"] = "No source could be ingested. Review the per-source result."
            else:
                response["status"] = "failed"
                response["error"] = "Ingestion failed. Check server logs with the job ID."

    return response


# ── UI ────────────────────────────────────────────────────────────────────────

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_UI_PATH = _PROJECT_ROOT / "ui.html"
_STATIC_PATH = _PROJECT_ROOT / "static"

app.mount("/static", StaticFiles(directory=_STATIC_PATH), name="static")


@app.get("/", include_in_schema=False)
def serve_ui():
    """Serve the chat UI at http://localhost:8000"""
    if _UI_PATH.exists():
        return FileResponse(_UI_PATH, media_type="text/html")
    return {"message": "UI not found. Open ui.html directly in your browser."}


# ── Health ─────────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    """Check that the API, Qdrant, Redis, and PostgreSQL are reachable."""
    # Qdrant
    try:
        get_store().client.get_collections()
        qdrant_status = "ok"
    except Exception as exc:
        logger.error(f"Qdrant health check failed: {exc}")
        qdrant_status = "error"

    # Redis / ARQ
    try:
        pool = _get_arq_pool()
        await pool.ping()
        redis_status = "ok"
    except Exception as exc:
        logger.error(f"Redis health check failed: {exc}")
        redis_status = "error"

    # PostgreSQL
    try:
        async with AsyncSessionLocal() as session:
            await session.execute(text("SELECT 1"))
        postgres_status = "ok"
    except Exception as exc:
        logger.error(f"PostgreSQL health check failed: {exc}")
        postgres_status = "error"

    overall = "ok" if (
        qdrant_status == "ok"
        and redis_status == "ok"
        and postgres_status == "ok"
        and _model_status == "ok"
    ) else "degraded"
    return HealthResponse(
        status=overall,
        qdrant=qdrant_status,
        redis=redis_status,
        postgres=postgres_status,
        models=_model_status,
    )


@app.get("/ready", response_model=HealthResponse, tags=["System"])
async def readiness_check():
    result = await health_check()
    if result.status != "ok":
        raise HTTPException(status_code=503, detail=result.model_dump())
    return result


# ── Collection Info ────────────────────────────────────────────────────────────

@app.get("/collection", response_model=CollectionInfoResponse, tags=["Collection"])
def get_collection_info(current_user: User = Depends(get_current_user)):
    """Return Qdrant collection metadata (point count, vector count, status). Requires authentication."""
    try:
        info = get_store().collection_info(user_id=current_user.id)
        return CollectionInfoResponse(**info)
    except Exception:
        logger.exception("Could not read collection information")
        raise HTTPException(status_code=404, detail="Collection is not available")


# ── Knowledge Capsules ───────────────────────────────────────────────────────

@app.get("/capsules", response_model=List[CapsuleResponse], tags=["Capsules"])
async def list_capsules(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """List the signed-in user's capsules with their durable sources."""
    return await _capsule_responses(db, current_user.id)


@app.get(
    "/capsules/{capsule_id}/summary",
    response_model=CapsuleSummaryResponse,
    tags=["Capsules"],
)
async def summarize_capsule(
    capsule_id: str,
    http_request: Request = None,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Return a grounded overview of the ready sources in one owned capsule."""
    import asyncio

    if http_request is not None:
        await enforce_limit(http_request, "query", current_user.id, settings.query_rate_limit, 60)
    capsule = await _require_owned_project(db, owner_id=current_user.id, project_key=capsule_id)
    ready_source_ids = list((await db.execute(
        select(Source.id).where(
            Source.capsule_id == capsule.id,
            Source.deleted_at.is_(None),
            Source.status.in_({"ready", "partial"}),
        )
    )).scalars())
    if not ready_source_ids:
        return CapsuleSummaryResponse(
            capsule_id=capsule.project_key,
            status="empty",
            summary="Bu kapsülde özetlenebilecek hazır belge bulunmuyor.",
        )

    source_filter = await _selected_source_filter(
        db,
        capsule=capsule,
        selected_source_ids=ready_source_ids,
    )
    pipeline = get_rag_pipeline()
    loop = asyncio.get_running_loop()

    def execute_summary():
        if not _query_slots.acquire(timeout=settings.query_queue_timeout_seconds):
            raise QueryCapacityError("Query capacity is temporarily exhausted")
        try:
            return pipeline.summarize_capsule(
                project_id=capsule.project_key,
                user_id=current_user.id,
                filter=source_filter,
            )
        finally:
            _query_slots.release()

    try:
        result = await loop.run_in_executor(None, execute_summary)
    except QueryCapacityError:
        raise HTTPException(status_code=503, detail="The query service is busy; retry shortly")
    except Exception:
        logger.exception("Capsule summary failed")
        raise HTTPException(status_code=500, detail="Capsule summary failed")

    if not result["chunks"]:
        return CapsuleSummaryResponse(
            capsule_id=capsule.project_key,
            status="empty",
            summary="Bu kapsülde özetlenebilecek indekslenmiş içerik bulunmuyor.",
        )

    return CapsuleSummaryResponse(
        capsule_id=capsule.project_key,
        status="ready",
        summary=result["summary"],
        sources=result["sources"],
        chunks=[
            ChunkResult(
                text=chunk.get("text", ""),
                score=chunk.get("score", 0.0),
                rerank_score=chunk.get("rerank_score"),
                source=chunk.get("source"),
                chunk_id=chunk.get("chunk_id"),
                page=chunk.get("page"),
                source_id=chunk.get("source_id"),
                parent_id=chunk.get("parent_id"),
                matched_child_text=chunk.get("matched_child_text"),
                matched_child_id=chunk.get("matched_child_id"),
            )
            for chunk in result["chunks"]
        ],
    )


@app.get("/trash", tags=["Recovery"])
async def list_recoverable_items(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """List soft-deleted capsules and sources that the user can restore."""
    capsules = list((await db.execute(
        select(Project)
        .where(Project.owner_id == current_user.id, Project.deleted_at.is_not(None))
        .order_by(Project.deleted_at.desc())
    )).scalars())
    sources = list((await db.execute(
        select(Source, Project)
        .join(Project, Source.capsule_id == Project.id)
        .where(
            Project.owner_id == current_user.id,
            Project.deleted_at.is_(None),
            Source.deleted_at.is_not(None),
        )
        .order_by(Source.deleted_at.desc())
    )).all())
    return {
        "capsules": [
            {
                "capsule_id": capsule.project_key,
                "name": capsule.name,
                "deleted_at": capsule.deleted_at.isoformat(),
            }
            for capsule in capsules
        ],
        "sources": [
            {
                "source_id": source.id,
                "capsule_id": capsule.project_key,
                "capsule_name": capsule.name,
                "display_name": source.display_name,
                "deleted_at": source.deleted_at.isoformat(),
            }
            for source, capsule in sources
        ],
    }


@app.post("/capsules", response_model=CapsuleResponse, status_code=201, tags=["Capsules"])
async def create_capsule(
    request: CapsuleCreate,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Create a capsule. The technical key is generated server-side."""
    capsule_key = f"capsule-{uuid4().hex}"
    capsule = await ensure_owned_project(
        db,
        owner_id=current_user.id,
        project_key=capsule_key,
        name=request.name,
    )
    return CapsuleResponse(
        id=capsule.id,
        capsule_id=capsule.project_key,
        name=capsule.name,
        source_count=0,
        ready_source_count=0,
        sources=[],
    )


@app.get("/capsules/{capsule_id}/sources", response_model=List[SourceResponse], tags=["Capsules"])
async def list_capsule_sources(
    capsule_id: str,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    capsule = await _require_owned_project(db, owner_id=current_user.id, project_key=capsule_id)
    sources = list((await db.execute(
        select(Source).where(Source.capsule_id == capsule.id, Source.deleted_at.is_(None)).order_by(Source.created_at)
    )).scalars())
    return [_source_response(source, capsule.project_key) for source in sources]


@app.delete("/capsules/{capsule_id}", tags=["Capsules"])
async def delete_capsule(
    capsule_id: str,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    capsule = await _require_owned_project(db, owner_id=current_user.id, project_key=capsule_id)
    active_sources = list((await db.execute(
        select(Source.display_name).where(
            Source.capsule_id == capsule.id,
            Source.status.in_({"queued", "processing"}),
        )
    )).scalars())
    if active_sources:
        raise HTTPException(
            status_code=409,
            detail="A capsule cannot be deleted while sources are being processed",
        )
    try:
        capsule.deleted_at = datetime.now(timezone.utc)
        await db.commit()
    except Exception:
        await db.rollback()
        logger.exception("Could not delete capsule")
        raise HTTPException(status_code=500, detail="Could not delete capsule")
    return {"status": "ok", "capsule_id": capsule_id}


@app.patch("/capsules/{capsule_id}", response_model=CapsuleResponse, tags=["Capsules"])
async def rename_capsule(capsule_id: str, request: CapsuleRename, current_user: User = Depends(get_current_user), db: AsyncSession = Depends(get_db)):
    capsule = await _require_owned_project(db, owner_id=current_user.id, project_key=capsule_id)
    capsule.name = request.name
    await db.commit()
    await db.refresh(capsule)
    return CapsuleResponse(id=capsule.id, capsule_id=capsule.project_key, name=capsule.name)


@app.post("/capsules/{capsule_id}/restore", tags=["Capsules"])
async def restore_capsule(capsule_id: str, current_user: User = Depends(get_current_user), db: AsyncSession = Depends(get_db)):
    capsule = (await db.execute(select(Project).where(Project.owner_id == current_user.id, Project.project_key == capsule_id, Project.deleted_at.is_not(None)))).scalar_one_or_none()
    if capsule is None:
        raise HTTPException(status_code=404, detail="Deleted capsule not found")
    capsule.deleted_at = None
    await db.commit()
    return {"status": "ok", "capsule_id": capsule_id}


@app.get("/capsules/{capsule_id}/history", tags=["Conversations"])
async def get_capsule_history(capsule_id: str, limit: int = Query(default=100, ge=1, le=200), current_user: User = Depends(get_current_user), db: AsyncSession = Depends(get_db)):
    capsule = await _require_owned_project(db, owner_id=current_user.id, project_key=capsule_id)
    messages = list((await db.execute(
        select(ConversationMessage).where(ConversationMessage.user_id == current_user.id, ConversationMessage.capsule_id == capsule.id)
        .order_by(ConversationMessage.created_at.desc()).limit(limit)
    )).scalars())
    return [
        {"id": item.id, "role": item.role, "content": item.content, "sources": item.sources or [], "chunks": item.chunks or [], "timestamp": item.created_at.isoformat()}
        for item in reversed(messages)
    ]


@app.post("/capsules/{capsule_id}/history", tags=["Conversations"])
async def add_capsule_history(capsule_id: str, request: ConversationMessageCreate, current_user: User = Depends(get_current_user), db: AsyncSession = Depends(get_db)):
    capsule = await _require_owned_project(db, owner_id=current_user.id, project_key=capsule_id)
    message = ConversationMessage(
        user_id=current_user.id, capsule_id=capsule.id, role=request.role, content=request.content,
        sources=request.sources, chunks=[chunk.model_dump(mode="json") for chunk in request.chunks],
    )
    db.add(message)
    await db.commit()
    return {"id": message.id, "status": "ok"}


@app.delete("/capsules/{capsule_id}/history", tags=["Conversations"])
async def clear_capsule_history(capsule_id: str, current_user: User = Depends(get_current_user), db: AsyncSession = Depends(get_db)):
    capsule = await _require_owned_project(db, owner_id=current_user.id, project_key=capsule_id)
    messages = list((await db.execute(select(ConversationMessage).where(ConversationMessage.user_id == current_user.id, ConversationMessage.capsule_id == capsule.id))).scalars())
    for message in messages:
        await db.delete(message)
    await db.commit()
    return {"status": "ok"}


@app.delete("/capsules/{capsule_id}/history/{message_id}", tags=["Conversations"])
async def delete_capsule_history_message(
    capsule_id: str,
    message_id: UUID,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Permanently remove one conversation message owned by the current user."""
    capsule = await _require_owned_project(db, owner_id=current_user.id, project_key=capsule_id)
    message = (await db.execute(
        select(ConversationMessage).where(
            ConversationMessage.id == str(message_id),
            ConversationMessage.user_id == current_user.id,
            ConversationMessage.capsule_id == capsule.id,
        )
    )).scalar_one_or_none()
    if message is None:
        raise HTTPException(status_code=404, detail="Conversation message not found")
    await db.delete(message)
    await db.commit()
    return {"status": "ok", "message_id": str(message_id)}


@app.get("/capsules/{capsule_id}/sources/{source_id}/content", tags=["Capsules"])
async def get_capsule_source_content(
    capsule_id: str,
    source_id: UUID,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    capsule = await _require_owned_project(db, owner_id=current_user.id, project_key=capsule_id)
    source = await db.get(Source, str(source_id))
    if source is None or source.capsule_id != capsule.id or source.deleted_at is not None:
        raise HTTPException(status_code=404, detail="Source not found")
    content = get_store().get_source_content_by_source_id(capsule.project_key, source.id, current_user.id)
    if not content:
        raise HTTPException(status_code=404, detail="Source content is not available yet")
    return {"source_id": source.id, "display_name": source.display_name, "content": content}


@app.delete("/capsules/{capsule_id}/sources/{source_id}", tags=["Capsules"])
async def delete_capsule_source(
    capsule_id: str,
    source_id: UUID,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    capsule = await _require_owned_project(db, owner_id=current_user.id, project_key=capsule_id)
    source = await db.get(Source, str(source_id))
    if source is None or source.capsule_id != capsule.id or source.deleted_at is not None:
        raise HTTPException(status_code=404, detail="Source not found")
    if source.status in {"queued", "processing"}:
        raise HTTPException(status_code=409, detail="A source cannot be deleted while it is being processed")
    try:
        source.deleted_at = datetime.now(timezone.utc)
        await db.commit()
    except Exception:
        await db.rollback()
        logger.exception("Could not delete capsule source")
        raise HTTPException(status_code=500, detail="Could not delete source")
    return {"status": "ok", "source_id": str(source_id)}


@app.post("/capsules/{capsule_id}/sources/{source_id}/restore", tags=["Capsules"])
async def restore_capsule_source(capsule_id: str, source_id: UUID, current_user: User = Depends(get_current_user), db: AsyncSession = Depends(get_db)):
    capsule = await _require_owned_project(db, owner_id=current_user.id, project_key=capsule_id)
    source = await db.get(Source, str(source_id))
    if source is None or source.capsule_id != capsule.id or source.deleted_at is None:
        raise HTTPException(status_code=404, detail="Deleted source not found")
    source.deleted_at = None
    await db.commit()
    return {"status": "ok", "source_id": str(source_id)}


@app.get("/projects", response_model=List[ProjectResponse], tags=["Projects"])
async def list_projects(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(
        select(Project).where(Project.owner_id == current_user.id).order_by(Project.created_at)
    )
    return [
        ProjectResponse(id=project.id, project_id=project.project_key, name=project.name)
        for project in result.scalars().all()
    ]


@app.post("/projects", response_model=ProjectResponse, status_code=201, tags=["Projects"])
async def create_project(
    request: ProjectCreate,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    existing = await get_owned_project(
        db,
        owner_id=current_user.id,
        project_key=request.project_id,
    )
    if existing is not None:
        raise HTTPException(status_code=409, detail="Project already exists")
    project = await ensure_owned_project(
        db,
        owner_id=current_user.id,
        project_key=request.project_id,
        name=request.name,
    )
    return ProjectResponse(id=project.id, project_id=project.project_key, name=project.name)


@app.delete("/projects/{project_id}", tags=["Projects"])
async def delete_project(
    project_id: str,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    project = await get_owned_project(db, owner_id=current_user.id, project_key=project_id)
    if project is None:
        raise HTTPException(status_code=404, detail="Project not found")
    try:
        store = get_store()
        store.delete_by_project(project_id=project_id, user_id=current_user.id)
        await db.execute(delete(ParentDocument).where(
            ParentDocument.project_id == project_id,
            ParentDocument.user_id == current_user.id,
        ))
        await db.delete(project)
        await db.commit()
    except Exception:
        await db.rollback()
        logger.exception("Could not delete project")
        raise HTTPException(status_code=500, detail="Could not delete project")
    return {"status": "ok", "project_id": project_id}


@app.get("/documents", tags=["Collection"])
def list_documents(current_user: User = Depends(get_current_user)):
    """
    Return a list of unique projects and their source documents owned by the logged-in user.
    """
    store = get_store()
    try:
        from collections import defaultdict

        from qdrant_client import models as qdrant_models

        if not store.client.collection_exists(store.collection_name):
            return {"projects": []}

        scroll_filter = qdrant_models.Filter(
            must=[
                qdrant_models.FieldCondition(
                    key="user_id",
                    match=qdrant_models.MatchValue(value=current_user.id),
                )
            ]
        )

        projects = defaultdict(lambda: defaultdict(int))
        offset = None
        while True:
            result = store.client.scroll(
                collection_name=store.collection_name,
                scroll_filter=scroll_filter,
                offset=offset,
                limit=100,
                with_payload=["source", "file_name", "document_id", "project_id", "user_id"],
                with_vectors=False,
            )
            points, next_offset = result
            for pt in points:
                payload = pt.payload or {}
                src = payload.get("source") or payload.get("file_name") or "unknown"
                document_id = payload.get("document_id") or src
                proj = payload.get("project_id", "default")
                projects[proj][(document_id, src)] += 1

            if next_offset is None:
                break
            offset = next_offset

        output_projects = []
        for proj, files in projects.items():
            total_chunks = sum(files.values())
            file_list = [
                {"file_id": document_id, "file_name": src.replace("\\", "/").split("/")[-1], "chunks": count}
                for (document_id, src), count in files.items()
            ]
            output_projects.append({
                "project_id": proj,
                "total_chunks": total_chunks,
                "files": file_list,
            })

        return {"projects": output_projects}
    except Exception:
        logger.exception("Could not list documents")
        raise HTTPException(status_code=500, detail="Could not list documents")


@app.delete("/collection/reset", tags=["Collection"])
async def reset_collection(current_user: User = Depends(get_current_user), db: AsyncSession = Depends(get_db)):
    """
    Soft-delete all active sources owned by the current user.
    """
    try:
        now = datetime.now(timezone.utc)
        sources = list((await db.execute(
            select(Source).join(Project).where(Project.owner_id == current_user.id, Project.deleted_at.is_(None), Source.deleted_at.is_(None))
        )).scalars())
        for source in sources:
            source.deleted_at = now
        await db.commit()
        return {"status": "ok", "reversible": True, "sources_removed": len(sources)}
    except Exception:
        await db.rollback()
        logger.exception("Could not reset user documents")
        raise HTTPException(status_code=500, detail="Could not reset documents")


@app.delete("/collection/delete_file", tags=["Collection"])
def delete_file(
    project_id: str = Query(...),
    file_id: str = Query(...),
    current_user: User = Depends(get_current_user),
):
    """Delete a specific file from a project owned by the current user."""
    store = get_store()
    try:
        store.delete_by_document(project_id, file_id, user_id=current_user.id)
        ParentDocumentStore().delete_by_document(
            project_id=project_id,
            document_id=file_id,
            user_id=current_user.id,
        )
        return {"status": "ok", "message": f"File '{file_id}' deleted from project '{project_id}'."}
    except Exception:
        logger.exception("Could not delete document")
        raise HTTPException(status_code=500, detail="Could not delete document")


@app.get("/documents/content", tags=["System"])
def get_document_content(
    project_id: str = Query(...),
    file_id: str = Query(...),
    current_user: User = Depends(get_current_user),
):
    """Get the reconstructed text content of a specific file."""
    store = get_store()
    try:
        content = store.get_source_content(project_id, file_id, user_id=current_user.id)
        if not content:
            raise HTTPException(status_code=404, detail="Document not found")
        return {"project_id": project_id, "file_id": file_id, "content": content}
    except HTTPException:
        raise
    except Exception:
        logger.exception("Could not read document content")
        raise HTTPException(status_code=500, detail="Could not read document content")


# ── Ingestion ──────────────────────────────────────────────────────────────────

_JOB_OWNER_PREFIX = "doc-rag:job-owner:"
_JOB_OWNER_TTL_SECONDS = 60 * 60 * 24


def _safe_upload_name(raw_name: str | None) -> str:
    candidate = (raw_name or "").strip()
    normalized = candidate.replace("\\", "/")
    if not candidate or "/" in normalized:
        raise HTTPException(status_code=400, detail="Invalid upload filename")
    filename = Path(normalized).name
    if filename in {"", ".", ".."}:
        raise HTTPException(status_code=400, detail="Invalid upload filename")
    if Path(filename).suffix.lower() not in settings.allowed_upload_extensions:
        raise HTTPException(status_code=415, detail=f"Unsupported file extension: {Path(filename).suffix}")
    if not re.fullmatch(r"[\w .()\-]+", filename, flags=re.UNICODE):
        raise HTTPException(status_code=400, detail="Filename contains unsupported characters")
    return filename


def _validate_upload_signature(path: Path) -> None:
    extension = path.suffix.lower()
    with path.open("rb") as source:
        prefix = source.read(4096)
    if extension == ".pdf" and not prefix.startswith(b"%PDF-"):
        raise HTTPException(status_code=415, detail=f"'{path.name}' is not a valid PDF")
    if extension == ".docx":
        if not zipfile.is_zipfile(path):
            raise HTTPException(status_code=415, detail=f"'{path.name}' is not a valid DOCX file")
        with zipfile.ZipFile(path) as archive:
            entries = archive.infolist()
            expanded_size = sum(entry.file_size for entry in entries)
            if len(entries) > 10_000 or expanded_size > settings.max_upload_size_mb * 5 * 1024 * 1024:
                raise HTTPException(status_code=413, detail=f"'{path.name}' expands beyond the safe DOCX limit")
    if extension in {".md", ".markdown", ".txt", ".text"} and b"\x00" in prefix:
        raise HTTPException(status_code=415, detail=f"'{path.name}' does not look like a text file")


async def _save_uploads(files: List[UploadFile], tmp_dir: Path) -> List[str]:
    if not files or len(files) > settings.max_upload_files:
        raise HTTPException(status_code=400, detail=f"Upload between 1 and {settings.max_upload_files} files")
    max_bytes = settings.max_upload_size_mb * 1024 * 1024
    saved_paths: List[str] = []
    seen_names: set[str] = set()
    for upload in files:
        filename = _safe_upload_name(upload.filename)
        key = filename.casefold()
        if key in seen_names:
            raise HTTPException(status_code=400, detail=f"Duplicate filename: {filename}")
        seen_names.add(key)
        destination = tmp_dir / filename
        written = 0
        try:
            with destination.open("xb") as output:
                while chunk := await upload.read(1024 * 1024):
                    written += len(chunk)
                    if written > max_bytes:
                        raise HTTPException(
                            status_code=413,
                            detail=f"'{filename}' exceeds the {settings.max_upload_size_mb} MB limit",
                        )
                    output.write(chunk)
        finally:
            await upload.close()
        if written == 0:
            raise HTTPException(status_code=400, detail=f"'{filename}' is empty")
        _validate_upload_signature(destination)
        saved_paths.append(str(destination))
    return saved_paths


async def _enqueue_ingestion(
    *,
    pool,
    project_id: str,
    sources: List[str],
    replace_project: bool,
    user_id: str,
    tmp_dir: str | None,
    source_id: str | None = None,
):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", project_id):
        raise HTTPException(status_code=422, detail="Invalid project_id")
    job_id = str(uuid4())
    job = await pool.enqueue_job(
        "run_ingestion",
        job_id,
        project_id,
        sources,
        replace_project,
        user_id,
        tmp_dir,
        source_id,
        _job_id=job_id,
    )
    if job is None:
        raise HTTPException(status_code=409, detail="An ingestion job with this ID already exists")
    await pool.setex(f"{_JOB_OWNER_PREFIX}{job_id}", _JOB_OWNER_TTL_SECONDS, user_id)
    await pool.setex(
        f"{_JOB_PROGRESS_PREFIX}{job_id}",
        _JOB_OWNER_TTL_SECONDS,
        json.dumps(IngestionProgress(stage="queued", percent=5, message="İşleme kuyruğa alındı").model_dump()),
    )
    return job


@app.post("/ingest/files", tags=["Ingestion"])
async def ingest_files(
    http_request: Request,
    files: List[UploadFile] = File(...),
    project_id: str = Form(default="default"),
    reset_collection: bool = Query(default=False),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """
    Upload files and enqueue ingestion as a Redis-backed background job.
    Returns immediately with a job_id — poll /ingest/status/{job_id} for progress.
    """
    await enforce_limit(http_request, "ingestion", current_user.id, settings.ingestion_rate_limit, 3600)
    await _require_owned_project(db, owner_id=current_user.id, project_key=project_id)
    pool = _get_arq_pool()
    upload_root = Path(settings.upload_tmp_root).resolve()
    upload_root.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix="doc-rag-", dir=upload_root))
    try:
        saved_paths = await _save_uploads(files, tmp_dir)
        file_names = [Path(path).name for path in saved_paths]
        job = await _enqueue_ingestion(
            pool=pool,
            project_id=project_id,
            sources=saved_paths,
            replace_project=reset_collection,
            user_id=current_user.id,
            tmp_dir=str(tmp_dir),
        )
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise

    logger.info(f"Enqueued ingestion job {job.job_id} for {file_names} by user {current_user.email}")
    return {"job_id": job.job_id, "status": "queued", "files": file_names}


@app.post("/ingest/urls", tags=["Ingestion"])
async def ingest_urls(
    http_request: Request,
    request: IngestURLsRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """
    Ingest from validated public HTTP(S) URLs as a Redis-backed background job.
    """
    await enforce_limit(http_request, "ingestion", current_user.id, settings.ingestion_rate_limit, 3600)
    await _require_owned_project(db, owner_id=current_user.id, project_key=request.project_id)
    pool = _get_arq_pool()

    url_strings = [str(url) for url in request.urls]
    job = await _enqueue_ingestion(
        pool=pool,
        project_id=request.project_id,
        sources=url_strings,
        replace_project=request.reset_collection,
        user_id=current_user.id,
        tmp_dir=None,
    )

    logger.info(f"Enqueued URL ingestion job {job.job_id} with {len(url_strings)} URL(s) by user {current_user.id}")
    return {"job_id": job.job_id, "status": "queued", "files": url_strings}


async def _enqueue_capsule_source(
    db: AsyncSession,
    *,
    capsule: Project,
    user_id: str,
    source_type: str,
    display_name: str,
    original_uri: str,
    ingestion_source: str,
    tmp_dir: str | None,
) -> tuple[Source, Any]:
    source = Source(
        capsule_id=capsule.id,
        source_type=source_type,
        display_name=display_name,
        original_uri=original_uri,
        status="queued",
    )
    db.add(source)
    await db.flush()
    try:
        job = await _enqueue_ingestion(
            pool=_get_arq_pool(),
            project_id=capsule.project_key,
            sources=[ingestion_source],
            replace_project=False,
            user_id=user_id,
            tmp_dir=tmp_dir,
            source_id=source.id,
        )
        source.job_id = str(job.job_id)
        await db.commit()
        await db.refresh(source)
        return source, job
    except Exception:
        await db.rollback()
        raise


@app.post("/capsules/{capsule_id}/sources/files", tags=["Capsules"])
async def add_capsule_file_sources(
    http_request: Request,
    capsule_id: str,
    files: List[UploadFile] = File(...),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Add files as independent, selectable sources in a capsule."""
    await enforce_limit(http_request, "ingestion", current_user.id, settings.ingestion_rate_limit, 3600)
    capsule = await _require_owned_project(db, owner_id=current_user.id, project_key=capsule_id)
    if not files or len(files) > settings.max_upload_files:
        raise HTTPException(status_code=400, detail=f"Upload between 1 and {settings.max_upload_files} files")
    upload_root = Path(settings.upload_tmp_root).resolve()
    upload_root.mkdir(parents=True, exist_ok=True)
    responses: list[dict[str, Any]] = []
    for upload in files:
        tmp_dir = Path(tempfile.mkdtemp(prefix="doc-rag-", dir=upload_root))
        try:
            # Keep the client-provided filename as the durable source label.
            # The saved path also contains the safe, sanitized version.
            source_filename = _safe_upload_name(upload.filename)
            saved_path = (await _save_uploads([upload], tmp_dir))[0]
            source, job = await _enqueue_capsule_source(
                db,
                capsule=capsule,
                user_id=current_user.id,
                source_type="file",
                display_name=source_filename,
                original_uri=source_filename,
                ingestion_source=saved_path,
                tmp_dir=str(tmp_dir),
            )
            responses.append({
                "source": _source_response(source, capsule.project_key).model_dump(mode="json"),
                "job_id": str(job.job_id),
                "status": "queued",
            })
        except Exception:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            raise
    return {"sources": responses}


@app.post("/capsules/{capsule_id}/sources/urls", tags=["Capsules"])
async def add_capsule_url_sources(
    http_request: Request,
    capsule_id: str,
    request: SourceURLsRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Add public URLs as independent, selectable sources in a capsule."""
    await enforce_limit(http_request, "ingestion", current_user.id, settings.ingestion_rate_limit, 3600)
    capsule = await _require_owned_project(db, owner_id=current_user.id, project_key=capsule_id)
    responses: list[dict[str, Any]] = []
    for url in request.urls:
        url_string = str(url)
        source, job = await _enqueue_capsule_source(
            db,
            capsule=capsule,
            user_id=current_user.id,
            source_type="url",
            display_name=url_string,
            original_uri=url_string,
            ingestion_source=url_string,
            tmp_dir=None,
        )
        responses.append({
            "source": _source_response(source, capsule.project_key).model_dump(mode="json"),
            "job_id": str(job.job_id),
            "status": "queued",
        })
    return {"sources": responses}


async def _sync_sources_for_job(db: AsyncSession, job_id: str, response: dict[str, Any]) -> None:
    sources = list((await db.execute(select(Source).where(Source.job_id == job_id))).scalars())
    if not sources:
        return
    status = str(response.get("status", "queued"))
    result = response.get("result") if isinstance(response.get("result"), dict) else {}
    for source in sources:
        if status in {"queued", "running"}:
            source.status = "processing"
        elif status == "complete":
            source.status = "ready"
            source.chunk_count = int(result.get("chunks_created", source.chunk_count) or 0)
            source.error_message = None
        elif status == "partial":
            source.status = "partial"
            source.chunk_count = int(result.get("chunks_created", source.chunk_count) or 0)
        elif status in {"failed", "not_found"}:
            source.status = "failed"
            source.error_message = str(response.get("error") or "Source ingestion failed")
    await db.commit()


@app.get("/ingest/status/{job_id}", tags=["Ingestion"])
async def ingest_status(
    job_id: UUID,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """
    Poll ingestion job status.
    status: queued | running | complete | partial | failed | not_found
    """
    pool = _get_arq_pool()
    job_id_str = str(job_id)
    owner = await pool.get(f"{_JOB_OWNER_PREFIX}{job_id_str}")
    if isinstance(owner, bytes):
        owner = owner.decode("utf-8", errors="replace")
    if owner != current_user.id:
        raise HTTPException(status_code=404, detail="Ingestion job not found")
    job = Job(job_id_str, pool)
    response = await _job_response(job)
    raw_progress = await pool.get(f"{_JOB_PROGRESS_PREFIX}{job_id_str}")
    if isinstance(raw_progress, bytes):
        raw_progress = raw_progress.decode("utf-8", errors="replace")
    if raw_progress:
        try:
            response["progress"] = IngestionProgress.model_validate_json(raw_progress).model_dump()
        except ValueError:
            logger.warning(f"Ignoring malformed ingestion progress for job {job_id_str}")
    if response["status"] in {"complete", "partial"}:
        response["progress"] = IngestionProgress(stage="ready", percent=100, message="Kaynak sorgulamaya hazır").model_dump()
    elif response["status"] in {"failed", "not_found"}:
        response["progress"] = IngestionProgress(stage="failed", percent=100, message="Kaynak işlenemedi").model_dump()
    await _sync_sources_for_job(db, job_id_str, response)
    return response


# ── Query ──────────────────────────────────────────────────────────────────────

@app.post("/query", response_model=QueryResponse, tags=["Query"])
async def query(
    request: QueryRequest,
    http_request: Request = None,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """
    Ask a question. Returns the generated answer with source citations.
    """
    import asyncio
    try:
        if http_request is not None:
            await enforce_limit(http_request, "query", current_user.id, settings.query_rate_limit, 60)
        capsule_key = request.capsule_id or request.project_id
        capsule = await _require_owned_project(db, owner_id=current_user.id, project_key=capsule_key)
        source_filter = await _selected_source_filter(
            db,
            capsule=capsule,
            selected_source_ids=request.selected_source_ids,
        )
        pipeline = get_rag_pipeline()
        loop = asyncio.get_running_loop()

        def execute_query():
            if not _query_slots.acquire(timeout=settings.query_queue_timeout_seconds):
                raise QueryCapacityError("Query capacity is temporarily exhausted")
            try:
                return pipeline.query(
                    question=request.question,
                    project_id=capsule_key,
                    user_id=current_user.id,
                    top_k=request.top_k,
                    top_n=request.top_n,
                    filter=source_filter,
                    conversation_history=[t.model_dump() for t in (request.conversation_history or [])],
                )
            finally:
                _query_slots.release()

        result = await loop.run_in_executor(None, execute_query)

        chunks = [
            ChunkResult(
                text=c.get("text", ""),
                score=c.get("score", 0.0),
                rerank_score=c.get("rerank_score"),
                source=c.get("source"),
                chunk_id=c.get("chunk_id"),
                page=c.get("page"),
                source_id=c.get("source_id"),
                parent_id=c.get("parent_id"),
                matched_child_text=c.get("matched_child_text"),
                matched_child_id=c.get("matched_child_id"),
            )
            for c in result.get("chunks", [])
        ]

        return QueryResponse(
            question=result["question"],
            answer=result["answer"],
            sources=result["sources"],
            chunks=chunks,
        )

    except HTTPException:
        raise
    except QueryCapacityError:
        raise HTTPException(status_code=503, detail="The query service is busy; retry shortly")
    except Exception:
        logger.exception("Query failed")
        raise HTTPException(status_code=500, detail="Query processing failed")


@app.post("/query/stream", tags=["Query"])
async def query_stream(
    request: QueryRequest,
    http_request: Request = None,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """
    Ask a question and receive a streaming text/event-stream response.
    """
    if http_request is not None:
        await enforce_limit(http_request, "query", current_user.id, settings.query_rate_limit, 60)
    capsule_key = request.capsule_id or request.project_id
    capsule = await _require_owned_project(db, owner_id=current_user.id, project_key=capsule_key)
    source_filter = await _selected_source_filter(
        db,
        capsule=capsule,
        selected_source_ids=request.selected_source_ids,
    )
    pipeline = get_rag_pipeline()

    def event_generator():
        acquired = False
        try:
            acquired = _query_slots.acquire(timeout=settings.query_queue_timeout_seconds)
            if not acquired:
                yield f"data: {json.dumps({'type': 'error', 'content': 'The query service is busy; retry shortly'})}\n\n"
                return
            for item in pipeline.stream_query(
                question=request.question,
                project_id=capsule_key,
                user_id=current_user.id,
                top_k=request.top_k,
                top_n=request.top_n,
                filter=source_filter,
                conversation_history=[t.model_dump() for t in (request.conversation_history or [])],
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
                            source_id=c.get("source_id"),
                            parent_id=c.get("parent_id"),
                            matched_child_text=c.get("matched_child_text"),
                            matched_child_id=c.get("matched_child_id"),
                        ).model_dump()
                        for c in item["chunks"]
                    ]

                yield f"data: {json.dumps(item)}\n\n"

        except Exception:
            logger.exception("Stream query failed")
            yield f"data: {json.dumps({'type': 'error', 'content': 'Query processing failed'})}\n\n"
        finally:
            if acquired:
                _query_slots.release()

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
