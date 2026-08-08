"""Small Redis-backed fixed-window limiter for public API abuse controls."""

from __future__ import annotations

import hashlib

from fastapi import HTTPException, Request

from src.config import get_settings


def client_ip(request: Request) -> str:
    settings = get_settings()
    if settings.trust_proxy_headers:
        forwarded = request.headers.get("x-forwarded-for", "")
        if forwarded:
            return forwarded.split(",", 1)[0].strip()
    return request.client.host if request.client else "unknown"


def _key_part(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:24]


async def enforce_limit(request: Request, scope: str, subject: str, limit: int, window_seconds: int) -> None:
    """Reject after ``limit`` requests in a Redis-backed fixed window."""
    redis = getattr(request.app.state, "redis", None)
    if redis is None:
        raise HTTPException(status_code=503, detail="Rate limiter is unavailable")
    key = f"rate:{scope}:{_key_part(subject)}"
    count = await redis.incr(key)
    if count == 1:
        await redis.expire(key, window_seconds)
    if count > limit:
        ttl = await redis.ttl(key)
        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded; retry later",
            headers={"Retry-After": str(max(1, ttl))},
        )
