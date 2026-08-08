import asyncio
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from pydantic import ValidationError

from src.api.models import UserCreate
from src.api.rate_limit import enforce_limit
from src.config import Settings


class FakeRedis:
    def __init__(self):
        self.values = {}

    async def incr(self, key):
        self.values[key] = self.values.get(key, 0) + 1
        return self.values[key]

    async def expire(self, key, seconds):
        return True

    async def ttl(self, key):
        return 42


def fake_request(*, forwarded="", trusted=False):
    return SimpleNamespace(
        app=SimpleNamespace(state=SimpleNamespace(redis=FakeRedis())),
        headers={"x-forwarded-for": forwarded} if forwarded else {},
        client=SimpleNamespace(host="192.0.2.10"),
    )


def test_registration_requires_an_invitation_token():
    with pytest.raises(ValidationError):
        UserCreate(email="user@example.com", password="password123")


def test_rate_limiter_rejects_excess_requests():
    request = fake_request()

    async def run():
        await enforce_limit(request, "query", "user-1", 1, 60)
        with pytest.raises(HTTPException) as error:
            await enforce_limit(request, "query", "user-1", 1, 60)
        assert error.value.status_code == 429
        assert error.value.headers["Retry-After"] == "42"

    asyncio.run(run())


def test_production_requires_proxy_header_trust():
    with pytest.raises(ValueError, match="TRUST_PROXY_HEADERS"):
        Settings(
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
        )
