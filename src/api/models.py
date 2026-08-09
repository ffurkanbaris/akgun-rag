"""
FastAPI Request / Response Models
==================================
Pydantic models for all API endpoints.
"""

from __future__ import annotations

from typing import Annotated, Any, List, Literal, Optional
from uuid import UUID

from pydantic import AnyHttpUrl, BaseModel, ConfigDict, EmailStr, Field, StringConstraints, field_validator

NonEmptyText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
ProjectId = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        min_length=1,
        max_length=128,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$",
    ),
]


# ── Auth Models ────────────────────────────────────────────────────────────────

class UserCreate(BaseModel):
    email: EmailStr = Field(..., description="User email address.")
    password: str = Field(..., min_length=8, max_length=72, description="Password (8-72 chars).")
    full_name: Optional[str] = Field(default=None, max_length=255, description="Full name of the user.")

    @field_validator("password")
    @classmethod
    def password_fits_bcrypt(cls, value: str) -> str:
        if len(value.encode("utf-8")) > 72:
            raise ValueError("Password must not exceed 72 UTF-8 bytes")
        return value


class UserLogin(BaseModel):
    email: EmailStr = Field(..., description="User email address.")
    password: str = Field(..., min_length=1, max_length=72, description="User password.")

    @field_validator("password")
    @classmethod
    def password_fits_bcrypt(cls, value: str) -> str:
        if len(value.encode("utf-8")) > 72:
            raise ValueError("Password must not exceed 72 UTF-8 bytes")
        return value


class UserResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    email: str
    full_name: Optional[str] = None
    is_active: bool
    is_superuser: bool


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserResponse


class ProjectCreate(BaseModel):
    project_id: ProjectId
    name: NonEmptyText = Field(max_length=255)


class ProjectResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    project_id: str
    name: str


# ── Knowledge Capsules & Sources ─────────────────────────────────────────────

class CapsuleCreate(BaseModel):
    name: NonEmptyText = Field(max_length=255)


class CapsuleRename(BaseModel):
    name: NonEmptyText = Field(max_length=255)


class SourceResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    capsule_id: str
    source_type: str
    display_name: str
    original_uri: Optional[str] = None
    status: str
    error_message: Optional[str] = None
    chunk_count: int = 0
    created_at: Any
    updated_at: Any


class CapsuleResponse(BaseModel):
    id: str
    capsule_id: str
    name: str
    source_count: int = 0
    ready_source_count: int = 0
    sources: List[SourceResponse] = Field(default_factory=list)


# ── Ingestion ──────────────────────────────────────────────────────────────────

class IngestURLsRequest(BaseModel):
    urls: List[AnyHttpUrl] = Field(..., min_length=1, max_length=20, description="HTTP(S) URLs to ingest.")
    project_id: ProjectId = Field(default="default", description="The project ID to ingest into.")
    reset_collection: bool = Field(
        default=False,
        description="Replace documents in this user's project before ingesting.",
    )


class SourceURLsRequest(BaseModel):
    urls: List[AnyHttpUrl] = Field(..., min_length=1, max_length=20, description="HTTP(S) URLs to add as sources.")


class IngestResponse(BaseModel):
    status: str
    sources: int
    pages_loaded: int
    chunks_created: int
    points_upserted: int


# ── Query ──────────────────────────────────────────────────────────────────────

class ConversationTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: NonEmptyText = Field(max_length=20000)


class QueryRequest(BaseModel):
    question: NonEmptyText = Field(..., max_length=4000, description="The user's question.")
    project_id: ProjectId = Field(default="default", description="The project ID to search within.")
    capsule_id: Optional[ProjectId] = Field(default=None, description="Preferred Kapsül ID; supersedes project_id.")
    selected_source_ids: Optional[List[UUID]] = Field(
        default=None,
        max_length=100,
        description="Source UUIDs selected for this query. Required by the Kapsül UI.",
    )
    top_k: Optional[int] = Field(default=None, ge=1, le=200, description="Max chunks to retrieve.")
    top_n: Optional[int] = Field(default=None, ge=1, le=50, description="Override reranking top-n.")
    conversation_history: Optional[List[ConversationTurn]] = Field(
        default_factory=list,
        max_length=20,
        description="Previous conversation turns sent by the UI for multi-turn context.",
    )


class ChunkResult(BaseModel):
    text: str
    score: float
    rerank_score: Optional[float] = None
    source: Optional[str] = None
    chunk_id: Optional[int] = None
    page: Optional[Any] = None
    source_id: Optional[str] = None
    parent_id: Optional[str] = None
    matched_child_text: Optional[str] = None
    matched_child_id: Optional[str] = None


class QueryResponse(BaseModel):
    question: str
    answer: str
    sources: List[str]
    chunks: List[ChunkResult]


class CapsuleSummaryResponse(BaseModel):
    capsule_id: str
    status: Literal["ready", "empty"]
    summary: str
    sources: List[str] = Field(default_factory=list)
    chunks: List[ChunkResult] = Field(default_factory=list)


class IngestionProgress(BaseModel):
    stage: Literal["queued", "extracting_text", "chunking", "embedding", "indexing", "ready", "failed"]
    percent: int = Field(ge=0, le=100)
    message: str


class ConversationMessageCreate(BaseModel):
    role: Literal["user", "assistant"]
    content: NonEmptyText = Field(max_length=20000)
    sources: list[str] = Field(default_factory=list, max_length=50)
    chunks: list[ChunkResult] = Field(default_factory=list, max_length=20)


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
    postgres: str = "unknown"
    models: str = "unknown"
    version: str = "1.0.0"
