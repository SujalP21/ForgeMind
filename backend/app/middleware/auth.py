"""
JWT Authentication middleware and dependency injection.

Architecture reference: Section 9.1 — Authentication

Provides:
- HTTPBearer token extraction
- JWT decode + validation (HS256 via python-jose)
- FastAPI dependency: get_current_user — injects authenticated user
- Optional dependency: get_current_user_optional — returns None for anonymous
- Middleware: X-Request-ID propagation
"""

from __future__ import annotations

import logging
import uuid
from typing import Any

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.config import get_settings

logger = logging.getLogger(__name__)

security = HTTPBearer(auto_error=False)


# ─── JWT helpers ─────────────────────────────────────────────────────────────

def decode_jwt(token: str) -> dict[str, Any]:
    """
    Decode and validate a JWT token.

    Returns the decoded payload dict.
    Raises HTTPException 401 on any validation failure.
    """
    try:
        from jose import JWTError, jwt  # type: ignore
    except ImportError:
        logger.error("auth: 'python-jose' not installed. Run: pip install python-jose[cryptography]")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Authentication service unavailable",
        )

    settings = get_settings()
    try:
        payload = jwt.decode(
            token,
            settings.secret_key,
            algorithms=[settings.jwt_algorithm],
            options={"require": ["sub", "exp"]},
        )
        return payload
    except JWTError as exc:
        logger.debug("auth: JWT validation failed: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired token",
            headers={"WWW-Authenticate": "Bearer"},
        )


def create_access_token(user_id: str, extra: dict | None = None) -> str:
    """
    Create a signed JWT access token.

    Args:
        user_id: The authenticated user's UUID (stored in 'sub' claim).
        extra: Optional extra claims to embed (e.g. email, role).

    Returns:
        Signed JWT string.
    """
    try:
        from jose import jwt  # type: ignore
    except ImportError:
        raise RuntimeError("python-jose not installed")

    import time

    settings = get_settings()
    expire = int(time.time()) + settings.access_token_expire_minutes * 60

    payload: dict[str, Any] = {
        "sub": user_id,
        "exp": expire,
        "iat": int(time.time()),
        "type": "access",
        **(extra or {}),
    }
    return jwt.encode(payload, settings.secret_key, algorithm=settings.jwt_algorithm)


# ─── FastAPI dependencies ─────────────────────────────────────────────────────

async def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(security),
) -> dict[str, Any]:
    """
    FastAPI dependency — validates JWT and returns the authenticated user payload.

    Injects into route handlers via:
        user = Depends(get_current_user)

    Returns:
        dict with at minimum: {sub: user_id, exp: ..., iat: ...}

    Raises:
        HTTP 401 — missing, expired, or invalid token
    """
    if not credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required",
            headers={"WWW-Authenticate": "Bearer"},
        )

    payload = decode_jwt(credentials.credentials)

    logger.debug("auth: authenticated user sub=%s", payload.get("sub", "?"))
    return payload


async def get_current_user_optional(
    credentials: HTTPAuthorizationCredentials | None = Depends(security),
) -> dict[str, Any] | None:
    """
    FastAPI dependency — like get_current_user but returns None instead of 401.

    Use for endpoints that support both authenticated and anonymous access.
    """
    if not credentials:
        return None
    try:
        return decode_jwt(credentials.credentials)
    except HTTPException:
        return None


async def require_user_id(user: dict = Depends(get_current_user)) -> str:
    """
    FastAPI dependency — extracts the string user_id from the JWT payload.

    Convenience shorthand:
        user_id: str = Depends(require_user_id)
    """
    user_id = user.get("sub")
    if not user_id:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token missing subject claim",
        )
    return user_id


# ─── Request-ID middleware ────────────────────────────────────────────────────

def get_request_id(request: Request) -> str:
    """
    Extract or generate a correlation ID for the request.

    Checks X-Request-ID header first; generates a UUID4 if absent.
    The ID is stored in request.state.request_id and returned in the
    X-Request-ID response header (set by RequestLoggingMiddleware).
    """
    request_id = request.headers.get("X-Request-ID", "")
    if not request_id:
        request_id = str(uuid.uuid4())
    request.state.request_id = request_id
    return request_id
