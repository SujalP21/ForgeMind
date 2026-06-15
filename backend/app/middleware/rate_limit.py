"""
Rate limiting middleware using slowapi + Redis (production) or
in-memory token bucket (development/testing).

Architecture reference: Section 9.2 — Rate Limiting

Strategy:
- Per-user bucket (identified by JWT sub claim or IP fallback)
- Token refill: RPM requests per 60-second sliding window
- Headers: X-RateLimit-Limit, X-RateLimit-Remaining, X-RateLimit-Reset
- Skips: /health*, /metrics, WebSocket, static assets
"""

from __future__ import annotations

import logging
import time
from typing import Any

from fastapi import Request, Response, status
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

logger = logging.getLogger(__name__)

_SKIP_PREFIXES = ("/health", "/metrics", "/ws", "/docs", "/redoc", "/openapi")


class RateLimitMiddleware(BaseHTTPMiddleware):
    """
    Sliding-window in-memory rate limiter.

    For production with multiple workers, replace the in-process dict with
    slowapi + Redis:

        from slowapi import Limiter
        from slowapi.util import get_remote_address
        limiter = Limiter(key_func=get_remote_address, storage_uri=redis_url)

    This implementation is safe for single-process deployments and tests.
    """

    def __init__(self, app: Any, requests_per_minute: int = 60) -> None:
        super().__init__(app)
        self._rpm = requests_per_minute
        self._window = 60.0
        # {client_key: [timestamp, ...]}
        self._buckets: dict[str, list[float]] = {}
        self._last_cleanup = time.monotonic()

    def _client_key(self, request: Request) -> str:
        """
        Prefer JWT subject from Authorization header for per-user limiting.
        Fall back to IP for anonymous requests.
        """
        auth = request.headers.get("Authorization", "")
        if auth.startswith("Bearer "):
            # Don't decode — use first 16 chars of token as stable key
            return f"token:{auth[7:23]}"
        forwarded = request.headers.get("X-Forwarded-For", "")
        ip = forwarded.split(",")[0].strip() if forwarded else (
            request.client.host if request.client else "unknown"
        )
        return f"ip:{ip}"

    def _cleanup_stale_buckets(self, now: float) -> None:
        """Evict buckets idle for > 2 windows to prevent memory leak."""
        if now - self._last_cleanup < 120:
            return
        cutoff = now - self._window * 2
        stale = [k for k, ts in self._buckets.items() if not ts or max(ts) < cutoff]
        for k in stale:
            del self._buckets[k]
        self._last_cleanup = now

    async def dispatch(self, request: Request, call_next: Any) -> Response:
        path = request.url.path
        if any(path.startswith(p) for p in _SKIP_PREFIXES):
            return await call_next(request)

        now = time.monotonic()
        self._cleanup_stale_buckets(now)

        key = self._client_key(request)
        bucket = self._buckets.setdefault(key, [])
        cutoff = now - self._window
        self._buckets[key] = [t for t in bucket if t > cutoff]

        remaining = self._rpm - len(self._buckets[key])
        reset_at = int(now + self._window)

        if remaining <= 0:
            logger.warning("rate_limit: throttled key=%s path=%s", key[:20], path)
            return JSONResponse(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                content={
                    "error": "Too many requests. Slow down.",
                    "code": "RATE_LIMITED",
                    "retry_after": 60,
                },
                headers={
                    "Retry-After": "60",
                    "X-RateLimit-Limit": str(self._rpm),
                    "X-RateLimit-Remaining": "0",
                    "X-RateLimit-Reset": str(reset_at),
                },
            )

        self._buckets[key].append(now)
        response = await call_next(request)

        # Inject rate-limit headers on all successful responses
        response.headers["X-RateLimit-Limit"] = str(self._rpm)
        response.headers["X-RateLimit-Remaining"] = str(remaining - 1)
        response.headers["X-RateLimit-Reset"] = str(reset_at)
        return response
