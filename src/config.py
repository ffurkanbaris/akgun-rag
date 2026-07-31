"""
Centralized configuration using Pydantic BaseSettings.
All values are read from environment variables / .env file.
"""

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── Qdrant ────────────────────────────────────────────────────────────────
    qdrant_url: str = Field(default="http://localhost:6333")
    qdrant_grpc_port: int = Field(default=6334)
    qdrant_prefer_grpc: bool = Field(default=True)
    qdrant_api_key: str | None = Field(default=None)
    qdrant_collection: str = Field(default="doc_rag")

    # ── Google Gemini ─────────────────────────────────────────────────────────
    google_api_key: str = Field(default="")
    gemini_model: str = Field(default="gemini-1.5-pro")

    # ── Embedding & Reranking ─────────────────────────────────────────────────
    bge_model_name: str = Field(default="BAAI/bge-m3")
    bge_reranker_name: str = Field(default="BAAI/bge-reranker-v2-m3")
    embedding_device: Literal["cuda", "cpu"] = Field(default="cuda")
    embedding_fp16: bool = Field(default=True)
    embedding_batch_size: int = Field(default=32)

    # ── Retrieval ─────────────────────────────────────────────────────────────
    retrieval_top_k: int = Field(default=50)   # Candidates from hybrid search
    rerank_top_n: int = Field(default=5)        # Final chunks to LLM
    hybrid_alpha: float = Field(default=0.5)    # 0=sparse only, 1=dense only

    # ── Chunking ──────────────────────────────────────────────────────────────
    chunk_size: int = Field(default=512)
    chunk_overlap: int = Field(default=50)

    # ── API ───────────────────────────────────────────────────────────────────
    api_host: str = Field(default="0.0.0.0")
    api_port: int = Field(default=8000)
    api_reload: bool = Field(default=True)

    # ── Redis / ARQ Task Queue ────────────────────────────────────────────────
    redis_url: str = Field(default="redis://localhost:6379")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached singleton Settings instance."""
    return Settings()
