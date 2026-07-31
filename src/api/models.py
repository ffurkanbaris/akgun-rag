"""
FastAPI Request / Response Models
==================================
Pydantic models for all API endpoints.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


# ── Ingestion ──────────────────────────────────────────────────────────────────

class IngestURLsRequest(BaseModel):
    urls: List[str] = Field(..., description="List of web URLs or file paths to ingest.")
    project_id: Optional[str] = Field(default="default", description="The project ID to ingest into.")
    reset_collection: bool = Field(
        default=False,
        description="Drop and recreate the Qdrant collection before ingesting.",
    )


class IngestResponse(BaseModel):
    status: str
    sources: int
    pages_loaded: int
    chunks_created: int
    points_upserted: int


# ── Query ──────────────────────────────────────────────────────────────────────

class ConversationTurn(BaseModel):
    role: str   # "user" or "assistant"
    content: str


class QueryRequest(BaseModel):
    question: str = Field(..., description="The user's question.")
    project_id: Optional[str] = Field(default="default", description="The project ID to search within.")
    top_k: Optional[int] = Field(default=None, description="Max chunks to retrieve.")
    top_n: Optional[int] = Field(default=None, description="Override reranking top-n.")
    conversation_history: Optional[List[ConversationTurn]] = Field(
        default=[],
        description="Previous conversation turns sent by the UI for multi-turn context.",
    )


class ChunkResult(BaseModel):
    text: str
    score: float
    rerank_score: Optional[float] = None
    source: Optional[str] = None
    chunk_id: Optional[int] = None
    page: Optional[Any] = None


class QueryResponse(BaseModel):
    question: str
    answer: str
    sources: List[str]
    chunks: List[ChunkResult]


# ── Collection Info ────────────────────────────────────────────────────────────

class CollectionInfoResponse(BaseModel):
    name: str
    vectors_count: Optional[int] = None
    points_count: Optional[int] = None
    status: Optional[str] = None


# ── Health ────────────────────────────────────────────────────────────────────

class HealthResponse(BaseModel):
    status: str
    qdrant: str
    redis: str = "unknown"
    version: str = "1.0.0"
