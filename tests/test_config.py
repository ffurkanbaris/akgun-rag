import pytest
from pydantic import ValidationError

from src.config import Settings


def test_chunk_overlap_must_be_smaller_than_chunk_size():
    with pytest.raises(ValidationError, match="CHUNK_OVERLAP"):
        Settings(_env_file=None, chunk_size=128, chunk_overlap=128)


def test_parent_overlap_and_semantic_minimum_are_validated():
    with pytest.raises(ValidationError, match="PARENT_CHUNK_OVERLAP"):
        Settings(_env_file=None, parent_chunk_size=128, parent_chunk_overlap=128)
    with pytest.raises(ValidationError, match="SEMANTIC_CHUNK_MIN_TOKENS"):
        Settings(_env_file=None, chunk_size=128, semantic_chunk_min_tokens=129)


def test_default_overlap_is_twelve_percent_for_child_and_parent_passages():
    settings = Settings(_env_file=None)
    assert settings.chunk_overlap == 46
    assert settings.parent_chunk_overlap == 184
    assert settings.parent_retrieval_top_n == 4


def test_ingestion_job_timeout_has_safe_default():
    assert Settings(_env_file=None).ingestion_job_timeout_seconds == 900


def test_llm_output_and_continuation_defaults_are_bounded():
    settings = Settings(_env_file=None)
    assert settings.llm_max_output_tokens == 4096
    assert settings.llm_max_continuations == 2
    with pytest.raises(ValidationError):
        Settings(_env_file=None, llm_max_continuations=5)


def test_production_rejects_default_secret():
    with pytest.raises(ValidationError, match="JWT_SECRET_KEY"):
        Settings(
            _env_file=None,
            environment="production",
            google_api_key="configured",
            api_reload=False,
        )


def test_allowed_upload_extensions_are_normalized():
    settings = Settings(_env_file=None, upload_allowed_extensions="pdf, .TXT")
    assert settings.allowed_upload_extensions == {".pdf", ".txt"}


def test_production_accepts_only_authenticated_infrastructure():
    settings = Settings(
        _env_file=None,
        environment="production",
        google_api_key="configured",
        jwt_secret_key="j" * 48,
        qdrant_api_key="q" * 48,
        postgres_url="postgresql+asyncpg://postgres:strong@postgres:5432/doc_rag",
        redis_url="redis://:strong@redis:6379",
        upload_tmp_root="/var/lib/doc-rag/uploads",
        api_reload=False,
        api_docs_enabled=False,
        trust_proxy_headers=True,
    )
    assert settings.environment == "production"


def test_production_rejects_placeholder_google_key():
    with pytest.raises(ValidationError, match="GOOGLE_API_KEY"):
        Settings(
            _env_file=None,
            environment="production",
            google_api_key="YOUR_GOOGLE_API_KEY_HERE",
            jwt_secret_key="j" * 48,
            qdrant_api_key="q" * 48,
            postgres_url="postgresql+asyncpg://postgres:strong@postgres:5432/doc_rag",
            redis_url="redis://:strong@redis:6379",
            upload_tmp_root="/var/lib/doc-rag/uploads",
            api_reload=False,
            api_docs_enabled=False,
        )
