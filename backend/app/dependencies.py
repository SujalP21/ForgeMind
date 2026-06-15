"""
FastAPI Dependency Injection — centralised dependency providers.

Architecture reference: Section 2 (Services), Section 9.1 (Auth)

Design decisions:
─────────────────
1.  DB session (get_db)
    Per-request yield dependency: opens a transactional session, commits on
    success, rolls back on exception, always closes.  Never reused across
    requests — SQLAlchemy's async session is NOT thread/task safe to share.

2.  Per-request services (AgentRegistryService, MemoryService)
    These take an AsyncSession constructor argument, so they are also
    per-request.  They are created inside Depends(get_db) so the session
    they hold always matches the request-scoped session.

3.  Process singletons (LLMGateway, ObservabilityService, SandboxService,
    GitHubService, DeploymentService)
    These are stateless or manage their own internal state (Docker pool,
    metrics counters, token manager).  They are created once at module-import
    time behind a threading.Lock and cached for the lifetime of the process.
    FastAPI's Depends system is then used only to *surface* them — no actual
    construction occurs per-request.

    Why not app.state?  Using module-level singletons avoids having to thread
    `request.app` through every dependency call-site and makes unit-testing
    easier (swap the singleton before test).

4.  No circular imports
    This module imports nothing from `app.api.*` or `app.orchestrator.*`.
    It only imports from `app.db.*`, `app.services.*`, `app.llm_gateway.*`,
    `app.middleware.auth`, and `app.config`.

5.  Async-safety
    All singleton construction is guarded by asyncio.Lock (created lazily)
    so concurrent first-requests don't race to build two instances.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncGenerator
from typing import Annotated

from fastapi import Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════════
# SINGLETON REGISTRY
# Stores process-lifetime service instances; guarded by asyncio.Lock.
# ═══════════════════════════════════════════════════════════════════════════════

_singletons: dict[str, object] = {}
_singleton_lock: asyncio.Lock | None = None


def _get_lock() -> asyncio.Lock:
    """Lazily create the asyncio.Lock (must happen inside an event loop)."""
    global _singleton_lock
    if _singleton_lock is None:
        _singleton_lock = asyncio.Lock()
    return _singleton_lock


async def _get_singleton(key: str, factory):  # type: ignore[type-arg]
    """
    Retrieve or create a singleton service instance.

    Thread-safe via asyncio.Lock — only one coroutine constructs the instance
    even if several concurrent requests arrive before it is ready.
    """
    if key not in _singletons:
        async with _get_lock():
            # Double-checked locking pattern
            if key not in _singletons:
                logger.debug("dependencies: constructing singleton '%s'", key)
                _singletons[key] = factory()
    return _singletons[key]


# Public helper for tests — clears all singletons so factories run again.
def clear_singletons() -> None:
    """Reset all process-lifetime singletons. Call in test teardown."""
    _singletons.clear()


# ═══════════════════════════════════════════════════════════════════════════════
# 1. DATABASE SESSION  (per-request)
# ═══════════════════════════════════════════════════════════════════════════════

async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """
    Yield a transactional async database session scoped to the HTTP request.

    - Commits automatically on a clean return.
    - Rolls back automatically on any exception.
    - Always closes the session in the finally block.

    Usage:
        @router.get("/items")
        async def list_items(db: DbDep):
            ...
    """
    from app.db.session import async_session_factory

    async with async_session_factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()


# Annotated shorthand for use in route signatures
DbDep = Annotated[AsyncSession, Depends(get_db)]


# ═══════════════════════════════════════════════════════════════════════════════
# 2. AUTHENTICATION  (per-request)
# ═══════════════════════════════════════════════════════════════════════════════



from fastapi.security import HTTPBearer as _HTTPBearer, HTTPAuthorizationCredentials as _Creds

_bearer = _HTTPBearer(auto_error=False)


async def get_current_user_from_token(
    credentials: Annotated[_Creds | None, Depends(_bearer)],
) -> dict:
    """
    Validate the JWT Bearer token and return the decoded payload.

    This is the *actual* dependency wired to CurrentUserDep.
    Kept separate from get_current_user() to avoid re-declaring the
    HTTPBearer dependency in every call site.
    """
    if not credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required",
            headers={"WWW-Authenticate": "Bearer"},
        )

    from app.middleware.auth import decode_jwt
    return decode_jwt(credentials.credentials)


async def get_current_user_optional(
    credentials: Annotated[_Creds | None, Depends(_bearer)],
) -> dict | None:
    """
    Like get_current_user_from_token but returns None instead of raising 401.
    Use on endpoints that support both authenticated and anonymous access.
    """
    if not credentials:
        return None
    try:
        from app.middleware.auth import decode_jwt
        return decode_jwt(credentials.credentials)
    except HTTPException:
        return None


async def require_user_id(
    user: Annotated[dict, Depends(get_current_user_from_token)],
) -> str:
    """
    Extract the string user_id (JWT `sub` claim).
    Convenience shorthand for routes that only need the user_id.

    Usage:
        @router.delete("/projects/{id}")
        async def delete_project(user_id: UserIdDep, ...):
    """
    user_id: str | None = user.get("sub")
    if not user_id:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token is missing subject claim",
        )
    return user_id


# Alias: get_current_user is the public name required by the architecture spec.
# It delegates to get_current_user_from_token which holds the full implementation.
get_current_user = get_current_user_from_token

# Annotated shorthands
CurrentUserDep  = Annotated[dict,        Depends(get_current_user_from_token)]
OptionalUserDep = Annotated[dict | None, Depends(get_current_user_optional)]
UserIdDep       = Annotated[str,         Depends(require_user_id)]


# ═══════════════════════════════════════════════════════════════════════════════
# 3. AGENT REGISTRY SERVICE  (per-request — needs AsyncSession)
# ═══════════════════════════════════════════════════════════════════════════════

async def get_agent_registry(
    db: DbDep,
) -> "AgentRegistryService":  # noqa: F821 — forward ref resolved at runtime
    """
    Return an AgentRegistryService bound to the request's DB session.

    Per-request: each request gets its own service+session pair so DB
    transactions are request-scoped and isolated.

    Usage:
        @router.get("/agents")
        async def list_agents(registry: AgentRegistryDep):
            return await registry.list_all_active()
    """
    from app.services.agent_registry import AgentRegistryService
    return AgentRegistryService(db)


AgentRegistryDep = Annotated["AgentRegistryService", Depends(get_agent_registry)]  # type: ignore[type-arg]


# ═══════════════════════════════════════════════════════════════════════════════
# 4. MEMORY SERVICE  (per-request — needs AsyncSession)
# ═══════════════════════════════════════════════════════════════════════════════

async def get_memory_service(
    db: DbDep,
) -> "MemoryService":  # noqa: F821
    """
    Return a MemoryService bound to the request's DB session.

    Per-request: memory writes from one agent invocation must not bleed
    into another request's transaction.

    Usage:
        @router.post("/projects/{id}/memories")
        async def store_memory(svc: MemoryServiceDep, ...):
            await svc.store_memory(...)
    """
    from app.services.memory_service import MemoryService
    return MemoryService(db)


MemoryServiceDep = Annotated["MemoryService", Depends(get_memory_service)]  # type: ignore[type-arg]


# ═══════════════════════════════════════════════════════════════════════════════
# 5. LLM GATEWAY  (process singleton)
# ═══════════════════════════════════════════════════════════════════════════════

async def get_llm_gateway() -> "LLMGateway":  # noqa: F821
    """
    Return the process-lifetime LLMGateway singleton.

    LLMGateway is stateless except for the ProviderRouter's circuit-breaker
    health dict, which is intentionally shared across requests.  Constructing
    it once avoids re-building the provider registry on every request.

    Usage:
        @router.post("/test-llm")
        async def test_llm(gateway: LLMGatewayDep):
            result = await gateway.generate(prompt="Hello")
    """
    from app.llm_gateway.gateway import LLMGateway
    return await _get_singleton("llm_gateway", LLMGateway)  # type: ignore[return-value]


LLMGatewayDep = Annotated["LLMGateway", Depends(get_llm_gateway)]  # type: ignore[type-arg]


# ═══════════════════════════════════════════════════════════════════════════════
# 6. OBSERVABILITY SERVICE  (process singleton)
# ═══════════════════════════════════════════════════════════════════════════════

async def get_observability_service() -> "ObservabilityService":  # noqa: F821
    """
    Return the process-lifetime ObservabilityService singleton.

    The MetricsRegistry inside ObservabilityService holds Prometheus counters
    that accumulate across all requests — it must be a singleton.

    Usage:
        @router.get("/metrics-summary")
        async def metrics(obs: ObservabilityDep):
            return obs.get_metrics_summary()
    """
    from app.services.observability_service import ObservabilityService
    return await _get_singleton("observability", ObservabilityService)  # type: ignore[return-value]


ObservabilityDep = Annotated["ObservabilityService", Depends(get_observability_service)]  # type: ignore[type-arg]


# ═══════════════════════════════════════════════════════════════════════════════
# 7. SANDBOX SERVICE  (process singleton)
# ═══════════════════════════════════════════════════════════════════════════════

async def get_sandbox_service() -> "SandboxService":  # noqa: F821
    """
    Return the process-lifetime SandboxService singleton.

    SandboxService owns the Docker container pool dict.  It must be a
    singleton so container references survive between the "create" and
    "execute" calls that may hit different route handlers in the same run.

    Usage:
        @router.post("/sandbox/execute")
        async def execute(sandbox: SandboxDep, ...):
            result = await sandbox.execute(container_id, command)
    """
    from app.services.sandbox_service import SandboxService
    return await _get_singleton("sandbox", SandboxService)  # type: ignore[return-value]


SandboxDep = Annotated["SandboxService", Depends(get_sandbox_service)]  # type: ignore[type-arg]


# ═══════════════════════════════════════════════════════════════════════════════
# 8. GITHUB SERVICE  (process singleton)
# ═══════════════════════════════════════════════════════════════════════════════

async def get_github_service() -> "GitHubService":  # noqa: F821
    """
    Return the process-lifetime GitHubService singleton.

    GitHubService holds a TokenManager (with Fernet key) that is expensive
    to initialise.  httpx clients are created per-call so there are no
    connection lifecycle issues with a singleton.

    Usage:
        @router.post("/projects/{id}/push")
        async def push(github: GitHubDep, ...):
            await github.push(workspace, remote_url, token=token)
    """
    from app.services.github_service import GitHubService
    return await _get_singleton("github", GitHubService)  # type: ignore[return-value]


GitHubDep = Annotated["GitHubService", Depends(get_github_service)]  # type: ignore[type-arg]


# ═══════════════════════════════════════════════════════════════════════════════
# 9. DEPLOYMENT SERVICE  (process singleton)
# ═══════════════════════════════════════════════════════════════════════════════

async def get_deployment_service() -> "DeploymentService":  # noqa: F821
    """
    Return the process-lifetime DeploymentService singleton.

    DeploymentService is pure-function over httpx calls with no mutable
    state — safe to share across all requests.

    Usage:
        @router.post("/projects/{id}/deploy")
        async def deploy(deployer: DeploymentDep, ...):
            result = await deployer.deploy_to_vercel(...)
    """
    from app.services.deployment_service import DeploymentService
    return await _get_singleton("deployment", DeploymentService)  # type: ignore[return-value]


DeploymentDep = Annotated["DeploymentService", Depends(get_deployment_service)]  # type: ignore[type-arg]


# ═══════════════════════════════════════════════════════════════════════════════
# CONVENIENCE RE-EXPORTS
# All public symbols that route modules import from this file.
# ═══════════════════════════════════════════════════════════════════════════════

__all__ = [
    # Raw dependency functions (for use with Depends())
    "get_db",
    "get_current_user",              # public alias → get_current_user_from_token
    "get_current_user_from_token",
    "get_current_user_optional",
    "require_user_id",
    "get_agent_registry",
    "get_memory_service",
    "get_llm_gateway",
    "get_observability_service",
    "get_sandbox_service",
    "get_github_service",
    "get_deployment_service",
    # Annotated shorthand types (for route function signatures)
    "DbDep",
    "CurrentUserDep",
    "OptionalUserDep",
    "UserIdDep",
    "AgentRegistryDep",
    "MemoryServiceDep",
    "LLMGatewayDep",
    "ObservabilityDep",
    "SandboxDep",
    "GitHubDep",
    "DeploymentDep",
    # Utilities
    "clear_singletons",
]
