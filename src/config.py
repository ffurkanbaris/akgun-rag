"""
Centralized configuration using Pydantic BaseSettings.
All values are read from environment variables / .env file.
"""

from functools import lru_cache
from pathlib import Path, PurePosixPath
from typing import Literal
from urllib.parse import urlparse

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    environment: Literal["development", "test", "production"] = Field(default="development")

    # ── Qdrant ────────────────────────────────────────────────────────────────
    qdrant_url: str = Field(default="http://localhost:6333")
    qdrant_grpc_port: int = Field(default=6334)
    qdrant_prefer_grpc: bool = Field(default=True)
    qdrant_api_key: str | None = Field(default=None)
    qdrant_collection: str = Field(default="doc_rag")

    # ── Database (PostgreSQL) ──────────────────────────────────────────────────
    postgres_url: str = Field(default="postgresql+asyncpg://postgres:postgres@localhost:5432/doc_rag")

    # ── Auth & Security ───────────────────────────────────────────────────────
    jwt_secret_key: str = Field(default="change-this-in-production-super-secret-key-123456789")
    jwt_algorithm: Literal["HS256", "HS384", "HS512"] = Field(default="HS256")
    jwt_access_token_expire_minutes: int = Field(default=15, ge=5, le=1440)
    refresh_token_expire_days: int = Field(default=7, ge=1, le=30)
    jwt_issuer: str = Field(default="doc-rag")
    jwt_audience: str = Field(default="doc-rag-api")

    # ── Google Gemini ─────────────────────────────────────────────────────────
    google_api_key: str = Field(default="")
    gemini_model: str = Field(default="gemini-2.5-flash")
    llm_timeout_seconds: float = Field(default=60.0, gt=0, le=300)
    llm_max_retries: int = Field(default=2, ge=0, le=10)
    llm_max_output_tokens: int = Field(default=4096, ge=128, le=8192)
    llm_max_continuations: int = Field(default=2, ge=0, le=4)
    llm_max_context_chars: int = Field(default=30000, ge=2000, le=200000)

    # ── Embedding & Reranking ─────────────────────────────────────────────────
    bge_model_name: str = Field(default="BAAI/bge-m3")
    bge_reranker_name: str = Field(default="BAAI/bge-reranker-v2-m3")
    reranker_max_length: int = Field(default=1024, ge=128, le=8192)
    embedding_device: Literal["cuda", "cpu"] = Field(default="cuda")
    embedding_fp16: bool = Field(default=True)
    embedding_batch_size: int = Field(default=32, ge=1, le=512)

    # ── Retrieval ─────────────────────────────────────────────────────────────
    retrieval_top_k: int = Field(default=50, ge=1, le=200)
    rerank_top_n: int = Field(default=5, ge=1, le=50)
    hybrid_alpha: float = Field(default=0.5, ge=0.0, le=1.0)
    rerank_min_score: float | None = Field(default=None)
    use_history_for_retrieval: bool = Field(default=True)

    # ── Chunking ──────────────────────────────────────────────────────────────
    # ``chunk_*`` continues to name the searchable child chunks so existing
    # deployments can migrate their environment files without a rename.
    chunk_size: int = Field(default=384, ge=64, le=4096)
    chunk_overlap: int = Field(default=46, ge=0, le=1024)
    semantic_chunk_min_tokens: int = Field(default=128, ge=32, le=4096)
    semantic_breakpoint_percentile: int = Field(default=90, ge=50, le=99)
    parent_chunk_size: int = Field(default=1536, ge=128, le=8192)
    parent_chunk_overlap: int = Field(default=184, ge=0, le=2048)
    parent_retrieval_top_n: int = Field(default=4, ge=1, le=50)
    llm_evidence_max_context_chars: int = Field(default=24000, ge=2000, le=200000)

    # ── API ───────────────────────────────────────────────────────────────────
    api_host: str = Field(default="0.0.0.0")
    api_port: int = Field(default=8000)
    api_reload: bool = Field(default=True)
    api_docs_enabled: bool = Field(default=True)
    cors_origins: str = Field(default="http://localhost:8000,http://127.0.0.1:8000")
    max_upload_files: int = Field(default=10, ge=1, le=100)
    max_upload_size_mb: int = Field(default=25, ge=1, le=500)
    max_concurrent_queries: int = Field(default=2, ge=1, le=32)
    query_queue_timeout_seconds: float = Field(default=10.0, gt=0, le=120)
    trust_proxy_headers: bool = Field(default=False)
    registration_rate_limit: int = Field(default=3, ge=1, le=100)
    login_ip_rate_limit: int = Field(default=10, ge=1, le=100)
    login_email_rate_limit: int = Field(default=5, ge=1, le=100)
    query_rate_limit: int = Field(default=12, ge=1, le=1000)
    ingestion_rate_limit: int = Field(default=6, ge=1, le=1000)
    upload_allowed_extensions: str = Field(default=".pdf,.docx,.md,.markdown,.txt,.text")
    upload_tmp_root: str = Field(default="./data/uploads")
    upload_orphan_ttl_hours: int = Field(default=24, ge=1, le=168)
    web_fetch_timeout_seconds: float = Field(default=20.0, gt=0, le=120)
    web_fetch_max_bytes: int = Field(default=5_000_000, ge=1024, le=50_000_000)
    allow_private_web_urls: bool = Field(default=False)

    # ── Redis / ARQ Task Queue ────────────────────────────────────────────────
    redis_url: str = Field(default="redis://localhost:6379")
    ingestion_job_timeout_seconds: int = Field(default=900, ge=60, le=3600)

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def allowed_upload_extensions(self) -> set[str]:
        return {
            ext.strip().lower() if ext.strip().startswith(".") else f".{ext.strip().lower()}"
            for ext in self.upload_allowed_extensions.split(",")
            if ext.strip()
        }

    @model_validator(mode="after")
    def validate_cross_field_settings(self) -> "Settings":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
        if self.semantic_chunk_min_tokens > self.chunk_size:
            raise ValueError("SEMANTIC_CHUNK_MIN_TOKENS cannot exceed CHUNK_SIZE")
        if self.parent_chunk_overlap >= self.parent_chunk_size:
            raise ValueError("PARENT_CHUNK_OVERLAP must be smaller than PARENT_CHUNK_SIZE")
        if self.rerank_top_n > self.retrieval_top_k:
            raise ValueError("RERANK_TOP_N cannot exceed RETRIEVAL_TOP_K")
        if self.environment == "production":
            insecure_secrets = {
                "",
                "change-this-in-production-super-secret-key-123456789",
            }
            if self.jwt_secret_key in insecure_secrets or len(self.jwt_secret_key) < 32:
                raise ValueError("A strong JWT_SECRET_KEY is required in production")
            placeholder_api_keys = {
                "YOUR_GOOGLE_API_KEY_HERE",
                "replace-with-your-google-api-key",
            }
            if not self.google_api_key or self.google_api_key.strip() in placeholder_api_keys:
                raise ValueError("GOOGLE_API_KEY is required in production")
            if self.api_reload:
                raise ValueError("API_RELOAD must be false in production")
            if self.api_docs_enabled:
                raise ValueError("API_DOCS_ENABLED must be false in production")
            if "*" in self.cors_origin_list:
                raise ValueError("Wildcard CORS origins are not allowed in production")
            if not (
                Path(self.upload_tmp_root).is_absolute()
                or PurePosixPath(self.upload_tmp_root).is_absolute()
            ):
                raise ValueError("UPLOAD_TMP_ROOT must be an absolute path in production")
            if not self.qdrant_api_key or len(self.qdrant_api_key) < 32:
                raise ValueError("A QDRANT_API_KEY of at least 32 characters is required in production")
            postgres_password = urlparse(self.postgres_url).password
            if not postgres_password or postgres_password == "postgres":
                raise ValueError("A non-default PostgreSQL password is required in production")
            if not urlparse(self.redis_url).password:
                raise ValueError("An authenticated REDIS_URL is required in production")
            if not self.trust_proxy_headers:
                raise ValueError("TRUST_PROXY_HEADERS must be true behind the production Caddy proxy")
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached singleton Settings instance."""
    return Settings()
