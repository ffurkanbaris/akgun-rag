"""
ARQ Worker
==========
Runs ingestion jobs as persistent, Redis-backed background tasks.

Start the worker in a separate terminal:
    python -m arq src.worker.WorkerSettings

Or with auto-reload during development:
    arq src.worker.WorkerSettings

How it works:
  1. FastAPI enqueues a job → stored in Redis.
  2. This worker process picks it up → runs ingestion.
  3. Result is saved back to Redis (ttl=24h).
  4. FastAPI /ingest/status/{job_id} reads result from Redis.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

from loguru import logger

from src.config import get_settings
from src.ingestion.pipeline import IngestionPipeline

_PROGRESS_PREFIX = "doc-rag:ingestion-progress:"
_PROGRESS_TTL_SECONDS = 60 * 60 * 24


async def _store_progress(ctx: Dict[str, Any], job_id: str, stage: str, percent: int, message: str) -> None:
    redis = ctx.get("redis")
    if redis is None:
        return
    payload = json.dumps({"stage": stage, "percent": percent, "message": message})
    await redis.setex(f"{_PROGRESS_PREFIX}{job_id}", _PROGRESS_TTL_SECONDS, payload)


def _safe_job_directory(value: str, upload_root: Path) -> Path:
    candidate = Path(value).resolve()
    root = upload_root.resolve()
    if candidate.parent != root or not candidate.name.startswith("doc-rag-"):
        raise ValueError("Unsafe ingestion temporary directory")
    return candidate


def _cleanup_orphan_uploads(upload_root: Path, ttl_hours: int) -> None:
    """Remove abandoned job directories while staying inside the configured root."""
    upload_root.mkdir(parents=True, exist_ok=True)
    cutoff = time.time() - (ttl_hours * 60 * 60)
    for candidate in upload_root.iterdir():
        if not candidate.is_dir() or not candidate.name.startswith("doc-rag-"):
            continue
        if candidate.stat().st_mtime >= cutoff:
            continue
        safe_candidate = _safe_job_directory(str(candidate), upload_root)
        shutil.rmtree(safe_candidate, ignore_errors=True)
        logger.info(f"Removed orphan upload directory: {safe_candidate.name}")

# ── Task Functions ─────────────────────────────────────────────────────────────

async def run_ingestion(
    ctx: Dict[str, Any],
    job_id: str,
    project_id: str,
    sources: List[str],
    reset_collection: bool,
    user_id: str,
    tmp_dir: Optional[str] = None,
    source_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    ARQ task: load → chunk → embed → upsert documents into Qdrant.

    Args:
        ctx:              ARQ context (contains shared pipeline instance).
        job_id:           Unique job ID (for logging).
        project_id:       Target project namespace in Qdrant.
        sources:          List of file paths or URLs to ingest.
        reset_collection: Replace documents in this user's project first.
        user_id:          User ID owner of these documents.
        tmp_dir:          Temporary directory to delete after ingestion.

    Returns:
        Ingestion stats dict: {sources, pages_loaded, chunks_created, points_upserted}
    """
    logger.info(f"[job {job_id}] Starting ingestion: {len(sources)} source(s), project='{project_id}', user='{user_id}'")
    try:
        settings = get_settings()
        upload_root = Path(settings.upload_tmp_root)
        safe_tmp_dir: Path | None = None
        if tmp_dir:
            safe_tmp_dir = _safe_job_directory(tmp_dir, upload_root)
        for source in sources:
            if urlparse(source).scheme in {"http", "https"}:
                continue
            source_path = Path(source).resolve()
            if safe_tmp_dir is None or source_path.parent != safe_tmp_dir:
                raise ValueError("Worker jobs may only read files from their assigned upload directory")

        pipeline: IngestionPipeline = ctx["ingestion_pipeline"]
        loop = asyncio.get_running_loop()
        await _store_progress(ctx, job_id, "extracting_text", 10, "İşleme hazırlanıyor")

        def report(stage: str, percent: int, message: str) -> None:
            asyncio.run_coroutine_threadsafe(
                _store_progress(ctx, job_id, stage, percent, message), loop
            )

        stats = await asyncio.to_thread(
            pipeline.ingest,
            sources=sources,
            project_id=project_id,
            user_id=user_id,
            reset_collection=reset_collection,
            source_id=source_id,
            progress_callback=report,
        )
        logger.info(f"[job {job_id}] Completed: {stats}")
        return stats
    except Exception as exc:
        await _store_progress(ctx, job_id, "failed", 100, "Kaynak işlenemedi")
        logger.error(f"[job {job_id}] Failed: {exc}")
        raise  # ARQ will mark the job as failed and optionally retry
    finally:
        if tmp_dir:
            candidate = Path(tmp_dir).resolve()
            try:
                candidate = _safe_job_directory(tmp_dir, Path(get_settings().upload_tmp_root))
                shutil.rmtree(candidate, ignore_errors=True)
                logger.debug(f"[job {job_id}] Cleaned up tmp dir: {candidate}")
            except ValueError:
                logger.error(f"[job {job_id}] Refused to remove unsafe tmp dir: {candidate}")


# ── Worker Lifecycle ───────────────────────────────────────────────────────────

async def startup(ctx: Dict[str, Any]) -> None:
    """
    Called once when the worker process starts.
    Heavy objects (pipeline, embedder, reranker) are loaded here
    and reused across all jobs — no cold-start per job.
    """
    logger.info("ARQ worker starting up — loading ingestion pipeline...")
    settings = get_settings()
    _cleanup_orphan_uploads(
        Path(settings.upload_tmp_root),
        settings.upload_orphan_ttl_hours,
    )
    ctx["ingestion_pipeline"] = IngestionPipeline(settings)
    logger.info("ARQ worker ready.")


async def shutdown(ctx: Dict[str, Any]) -> None:
    """Called once when the worker process shuts down."""
    logger.info("ARQ worker shutting down.")


# ── Worker Settings ────────────────────────────────────────────────────────────

class WorkerSettings:
    """
    ARQ worker configuration.

    Run with:
        python -m arq src.worker.WorkerSettings
    """
    from arq.connections import RedisSettings as _RedisSettings

    # Task functions this worker can execute
    functions = [run_ingestion]

    # Lifecycle hooks
    on_startup = startup
    on_shutdown = shutdown

    # Redis connection — must be a RedisSettings instance, NOT a classmethod
    redis_settings = _RedisSettings.from_dsn(get_settings().redis_url)

    # Job result TTL — keep results in Redis for 24 hours
    keep_result = 60 * 60 * 24  # seconds

    # Retry failed jobs up to 3 times with exponential backoff
    max_tries = 3

    # CPU embedding and semantic chunking can exceed ARQ's five-minute
    # default for larger uploads. This timeout covers the entire ingestion job.
    job_timeout = get_settings().ingestion_job_timeout_seconds

    # How many jobs this worker runs concurrently (GPU is single-threaded anyway)
    max_jobs = 1

    # Keep the ARQ health key fresh enough for the container healthcheck.
    health_check_interval = 30
