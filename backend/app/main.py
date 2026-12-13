"""
FastAPI Application Entrypoint — Multi-Agent Software Engineering Platform

Architecture reference: Section 1 (Overview), Section 2 (Services), Section 12 (Observability)

Startup sequence (order is critical — dependencies flow downward):
  1. Structured logging
  2. Database initialisation + pgvector extension
  3. LangGraph PostgreSQL checkpointer
  4. LLM Gateway health-check
  5. Agent Registry seed_defaults()
  6. Prometheus metrics mount
  7. Sandbox service warm-up (non-blocking)

Shutdown sequence:
  1. Sandbox: close Docker clients
  2. LangGraph: dispose checkpointer pool
  3. Database: dispose connection pool
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request, Response, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from app.config import get_settings

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════════
# STARTUP / SHUTDOWN HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

async def _startup_logging() -> None:
    """Step 1 — configure structured logging before anything else logs."""
    from app.services.observability_service import configure_logging
    configure_logging()
    logger.info("logging: initialised ✓")


async def _startup_database() -> None:
    """
    Step 2 — initialise the async SQLAlchemy engine and verify pgvector.

    In development/testing: creates tables via Base.metadata.create_all.
    In production: Alembic manages the schema; we only verify extensions.
    """
    from sqlalchemy import text
    from app.db.session import engine, init_db

    logger.info("database: initialising …")
    await init_db()

    # Explicit pgvector verification (init_db already does CREATE EXTENSION,
    # this confirms the extension is queryable)
    async with engine.connect() as conn:
        row = await conn.execute(text("SELECT extversion FROM pg_extension WHERE extname='vector'"))
        version = row.scalar()
        if not version:
            raise RuntimeError(
                "pgvector extension is not installed. "
                "Run: CREATE EXTENSION IF NOT EXISTS vector;"
            )
        logger.info("database: pgvector %s confirmed ✓", version)


async def _startup_checkpointer() -> None:
    """Step 3 — create the LangGraph AsyncPostgresSaver connection pool."""
    from app.orchestrator.checkpoint import create_checkpointer
    from app.orchestrator.graph import build_graph
    await create_checkpointer()
    build_graph()
    logger.info("checkpointer: LangGraph PostgreSQL saver ready ✓")


async def _startup_llm_gateway() -> None:
    """
    Step 4 — verify at least one LLM provider is configured.
    Instantiates the global LLMGateway registry and checks credentials.
    """
    settings = get_settings()
    configured: list[str] = []
    disabled: list[str] = []

    if settings.google_api_key:
        configured.append("gemini")
    else:
        disabled.append("gemini")

    if settings.anthropic_api_key:
        configured.append("claude")
    else:
        disabled.append("claude")

    if settings.openai_api_key:
        configured.append("openai")
    else:
        disabled.append("openai")

    if not configured:
        raise RuntimeError(
            "llm_gateway: NO LLM provider API keys are configured! "
            "Set GOOGLE_API_KEY, ANTHROPIC_API_KEY, or OPENAI_API_KEY."
        )

    logger.info("llm_gateway: providers enabled: %s ✓", configured)
    if disabled:
        logger.info("llm_gateway: providers disabled (missing keys): %s", disabled)


async def _startup_agent_registry(app: FastAPI) -> None:
    """
    Step 5 — seed the 13 default agent definitions into the database.

    Idempotent: uses ON CONFLICT DO NOTHING so re-runs are safe.
    Stores the registry service on app.state for health checks.
    """
    from app.db.session import async_session_factory
    from app.services.agent_registry import AgentRegistryService

    async with async_session_factory() as db:
        registry = AgentRegistryService(db)
        await registry.seed_default_agents()
        await db.commit()

    app.state.agent_registry_seeded = True
    logger.info("agent_registry: default agents seeded ✓")


async def _startup_prometheus(app: FastAPI) -> None:
    """
    Step 6 — mount Prometheus /metrics endpoint if prometheus_client is available.

    The MetricsRegistry in ObservabilityService already initialises Prometheus
    counters/histograms. Here we mount the exposition handler.
    """
    try:
        from prometheus_client import make_asgi_app, CollectorRegistry, CONTENT_TYPE_LATEST

        metrics_app = make_asgi_app()
        app.mount("/metrics", metrics_app)
        logger.info("prometheus: /metrics endpoint mounted ✓")
    except ImportError:
        logger.info("prometheus: prometheus_client not installed — /metrics disabled")


async def _startup_sandbox() -> None:
    """
    Step 7 — verify Docker daemon is reachable (non-blocking warning on failure).

    The actual container pool is lazy — containers are created on first task.
    """
    try:
        import docker  # type: ignore
        client = docker.from_env()
        info = client.info()
        client.close()
        logger.info(
            "sandbox: Docker daemon reachable (version=%s) ✓",
            info.get("ServerVersion", "?"),
        )
    except ImportError:
        logger.warning("sandbox: 'docker' package not installed — sandbox disabled")
    except Exception as exc:
        logger.warning("sandbox: Docker daemon not reachable (%s) — sandbox disabled", exc)


async def _shutdown_sandbox() -> None:
    """Shutdown Step 1 — close any open Docker clients."""
    try:
        import docker  # type: ignore
        # The SandboxService manages its own client lazily — nothing to close at
        # the app level since there is no module-level singleton client.
        logger.info("sandbox: shutdown complete")
    except ImportError:
        pass
    except Exception as exc:
        logger.warning("sandbox: shutdown error: %s", exc)


async def _shutdown_checkpointer() -> None:
    """Shutdown Step 2 — close LangGraph asyncpg pool."""
    from app.orchestrator.checkpoint import dispose_checkpointer
    await dispose_checkpointer()
    logger.info("checkpointer: pool disposed ✓")


async def _shutdown_database() -> None:
    """Shutdown Step 3 — dispose SQLAlchemy async engine pool."""
    from app.db.session import dispose_db
    await dispose_db()
    logger.info("database: connection pool disposed ✓")


# ═══════════════════════════════════════════════════════════════════════════════
# LIFESPAN
# ═══════════════════════════════════════════════════════════════════════════════

@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """
    FastAPI lifespan — manages full application lifecycle.

    All startup steps run sequentially (order matters).
    All shutdown steps run in reverse order, each guarded by try/except
    so one failure doesn't prevent others from running.
    """
    settings = get_settings()
    started_at = time.monotonic()

    # ── STARTUP ──────────────────────────────────────────────────────────────
    logger.info(
        "startup: %s v%s env=%s",
        settings.app_name, settings.app_version, settings.app_env,
    )

    await _startup_logging()
    await _startup_database()
    await _startup_checkpointer()
    await _startup_llm_gateway()
    await _startup_agent_registry(app)
    await _startup_prometheus(app)

    # Sandbox warm-up is non-blocking — don't fail startup if Docker is absent
    await _startup_sandbox()

    # Start app container TTL cleanup background loop
    _ttl_cleanup_task: asyncio.Task | None = None
    try:
        from app.services.app_lifecycle_service import ttl_cleanup_loop
        _ttl_cleanup_task = asyncio.create_task(ttl_cleanup_loop())
        logger.info("startup: TTL cleanup loop started")
    except Exception as exc:
        logger.warning("startup: TTL cleanup loop failed to start: %s", exc)

    elapsed = (time.monotonic() - started_at) * 1000
    logger.info("startup: complete in %.0fms ✓", elapsed)

    from app.services.workflow_worker import work_forever
    worker = asyncio.create_task(work_forever())
    yield  # ── APPLICATION RUNNING ─────────────────────────────────────────

    # ── SHUTDOWN ─────────────────────────────────────────────────────────────
    logger.info("shutdown: beginning graceful shutdown …")

    worker.cancel()
    await asyncio.gather(worker, return_exceptions=True)

    # Cancel TTL cleanup loop
    if _ttl_cleanup_task:
        _ttl_cleanup_task.cancel()
        try:
            await _ttl_cleanup_task
        except asyncio.CancelledError:
            pass

    for step_name, step_fn in [
        ("sandbox",      _shutdown_sandbox),
        ("checkpointer", _shutdown_checkpointer),
        ("database",     _shutdown_database),
    ]:
        try:
            await step_fn()
        except Exception as exc:
            logger.error("shutdown: %s failed: %s", step_name, exc)

    logger.info("shutdown: complete ✓")


# ═══════════════════════════════════════════════════════════════════════════════
# REQUEST LOGGING MIDDLEWARE
# ═══════════════════════════════════════════════════════════════════════════════

class RequestLoggingMiddleware(BaseHTTPMiddleware):
    """
    Log every HTTP request with method, path, status code, and duration.

    Skips: /health*, /metrics, /docs, /redoc, /openapi.json
    """

    _SKIP_PREFIXES = ("/health", "/metrics", "/docs", "/redoc", "/openapi")

    async def dispatch(self, request: Request, call_next: Any) -> Response:
        path = request.url.path
        if any(path.startswith(p) for p in self._SKIP_PREFIXES):
            return await call_next(request)

        start = time.monotonic()
        response = await call_next(request)
        duration_ms = (time.monotonic() - start) * 1000

        logger.info(
            "http: %s %s → %d (%.0fms)",
            request.method,
            path,
            response.status_code,
            duration_ms,
            extra={
                "method": request.method,
                "path": path,
                "status": response.status_code,
                "duration_ms": round(duration_ms, 1),
                "client": request.client.host if request.client else "unknown",
            },
        )
        return response


# ═══════════════════════════════════════════════════════════════════════════════
# RATE LIMITING MIDDLEWARE
# ═══════════════════════════════════════════════════════════════════════════════

class InMemoryRateLimitMiddleware(BaseHTTPMiddleware):
    """
    Simple token-bucket rate limiter (per IP, per minute).

    Uses an in-memory dict — suitable for single-process deployments.
    For multi-process production: replace with slowapi + Redis.

    Skips: /health*, /metrics, WebSocket upgrades
    """

    _SKIP_PREFIXES = ("/health", "/metrics", "/ws")

    def __init__(self, app: Any, requests_per_minute: int = 60) -> None:
        super().__init__(app)
        self._rpm = requests_per_minute
        self._window = 60.0          # seconds
        self._buckets: dict[str, list[float]] = {}

    async def dispatch(self, request: Request, call_next: Any) -> Response:
        path = request.url.path
        if any(path.startswith(p) for p in self._SKIP_PREFIXES):
            return await call_next(request)

        # Use forwarded IP if behind a proxy, else direct client IP
        client_ip = (
            request.headers.get("X-Forwarded-For", "").split(",")[0].strip()
            or (request.client.host if request.client else "unknown")
        )

        now = time.monotonic()
        bucket = self._buckets.setdefault(client_ip, [])

        # Evict timestamps outside the current window
        cutoff = now - self._window
        self._buckets[client_ip] = [t for t in bucket if t > cutoff]

        if len(self._buckets[client_ip]) >= self._rpm:
            logger.warning("rate_limit: throttled %s (%d req/min)", client_ip, self._rpm)
            return JSONResponse(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                content={
                    "error": "Too many requests",
                    "code": "RATE_LIMITED",
                    "retry_after": 60,
                },
                headers={"Retry-After": "60"},
            )

        self._buckets[client_ip].append(now)
        return await call_next(request)


# ═══════════════════════════════════════════════════════════════════════════════
# APPLICATION FACTORY
# ═══════════════════════════════════════════════════════════════════════════════

def create_app() -> FastAPI:
    """
    Build and configure the FastAPI application.

    Separated from module level so tests can call create_app() with
    their own settings without touching the global singleton.
    """
    settings = get_settings()

    app = FastAPI(
        title=settings.app_name,
        description=(
            "Autonomous multi-agent system that generates, reviews, debugs, "
            "and deploys full-stack web applications from natural language prompts."
        ),
        version=settings.app_version,
        lifespan=lifespan,
        docs_url="/docs" if settings.app_env != "production" else None,
        redoc_url="/redoc" if settings.app_env != "production" else None,
        openapi_url="/openapi.json" if settings.app_env != "production" else None,
        contact={
            "name": "ForgeMind",
            "url": "https://github.com/your-org/multi-agent-platform",
        },
        license_info={"name": "MIT"},
    )

    # ── Middleware (registration order = reverse execution order) ────────────
    #
    # Execution order on request  (first → last):
    #   CORS → GZip → RateLimit → RequestLogging → route handler
    # Execution order on response (last → first — standard ASGI reversal):
    #   route handler → RequestLogging → RateLimit → GZip → CORS

    # 1. CORS — must be outermost so pre-flight OPTIONS requests succeed
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.allowed_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=[
            "Authorization",
            "Content-Type",
            "X-Request-ID",
            "X-Forwarded-For",
        ],
        expose_headers=["X-Request-ID", "X-RateLimit-Remaining"],
        max_age=600,   # Pre-flight cache for 10 minutes
    )

    # 2. GZip — compress responses > 1KB
    app.add_middleware(GZipMiddleware, minimum_size=1024)

    # 3. Rate limiting — blocks abusive clients before request logging
    app.add_middleware(
        InMemoryRateLimitMiddleware,
        requests_per_minute=settings.rate_limit_per_minute,
    )

    # 4. Request logging — innermost so it sees the actual routed path
    app.add_middleware(RequestLoggingMiddleware)

    # ── Routers ──────────────────────────────────────────────────────────────
    # Single source of truth: app.api.__init__ assembles all sub-routers.
    # main.py only mounts the two aggregated routers.

    from app.api import api_router, ws_router

    app.include_router(api_router, prefix="/api/v1")
    app.include_router(ws_router,  prefix="/ws", tags=["websocket"])

    # ── Health endpoints ─────────────────────────────────────────────────────
    _register_health_routes(app)

    # ── Global exception handlers ────────────────────────────────────────────
    _register_exception_handlers(app)

    return app


# ═══════════════════════════════════════════════════════════════════════════════
# HEALTH ENDPOINTS
# ═══════════════════════════════════════════════════════════════════════════════

def _register_health_routes(app: FastAPI) -> None:
    """Register /health, /health/ready, and /health/live endpoints."""

    @app.get(
        "/health",
        tags=["health"],
        summary="Full system health — checks all dependencies",
        response_model=dict,
    )
    async def health() -> dict:
        """
        Full health check — verifies all runtime dependencies.

        Returns 200 if all checks pass, 503 if any critical check fails.
        Checks: postgres, pgvector, redis, docker, llm_providers
        """
        settings = get_settings()
        checks: dict[str, Any] = {}
        overall_healthy = True

        # ── PostgreSQL + pgvector ─────────────────────────────────────────
        try:
            from sqlalchemy import text
            from app.db.session import engine
            async with engine.connect() as conn:
                await conn.execute(text("SELECT 1"))
                row = await conn.execute(
                    text("SELECT extversion FROM pg_extension WHERE extname='vector'")
                )
                pgvector_version = row.scalar()
            checks["postgres"] = {"status": "ok"}
            checks["pgvector"] = {
                "status": "ok" if pgvector_version else "missing",
                "version": pgvector_version,
            }
            if not pgvector_version:
                overall_healthy = False
        except Exception as exc:
            checks["postgres"] = {"status": "error", "detail": str(exc)}
            checks["pgvector"] = {"status": "unknown"}
            overall_healthy = False

        # ── Redis ─────────────────────────────────────────────────────────
        try:
            import redis.asyncio as aioredis  # type: ignore
            r = aioredis.from_url(settings.redis_url, socket_connect_timeout=2)
            await r.ping()
            await r.aclose()
            checks["redis"] = {"status": "ok"}
        except ImportError:
            checks["redis"] = {"status": "not_installed"}
        except Exception as exc:
            checks["redis"] = {"status": "error", "detail": str(exc)}
            # Redis is non-critical in development — don't fail overall
            if settings.app_env == "production":
                overall_healthy = False

        # ── Docker / Sandbox ──────────────────────────────────────────────
        try:
            import docker  # type: ignore
            client = docker.from_env()
            info = client.info()
            client.close()
            checks["docker"] = {
                "status": "ok",
                "version": info.get("ServerVersion", "?"),
            }
        except ImportError:
            checks["docker"] = {"status": "not_installed"}
        except Exception as exc:
            checks["docker"] = {"status": "error", "detail": str(exc)}
            # Docker is non-critical for health — agents can run without sandbox
            if settings.app_env == "production":
                overall_healthy = False

        # ── LLM Providers ─────────────────────────────────────────────────
        provider_status: dict[str, str] = {}
        if settings.google_api_key:
            provider_status["gemini"] = "configured"
        if settings.anthropic_api_key:
            provider_status["claude"] = "configured"
        if settings.openai_api_key:
            provider_status["openai"] = "configured"

        if not provider_status:
            checks["llm_providers"] = {"status": "error", "detail": "no providers configured"}
            overall_healthy = False
        else:
            checks["llm_providers"] = {"status": "ok", "providers": provider_status}

        # ── LangGraph Checkpointer ────────────────────────────────────────
        try:
            from app.orchestrator.checkpoint import get_checkpointer
            cp = get_checkpointer()
            checks["checkpointer"] = {"status": "ok"}
        except RuntimeError:
            checks["checkpointer"] = {"status": "not_initialised"}
            overall_healthy = False
        except Exception as exc:
            checks["checkpointer"] = {"status": "error", "detail": str(exc)}
            overall_healthy = False

        status_code = status.HTTP_200_OK if overall_healthy else status.HTTP_503_SERVICE_UNAVAILABLE

        from fastapi.responses import JSONResponse
        return JSONResponse(
            status_code=status_code,
            content={
                "status": "healthy" if overall_healthy else "degraded",
                "version": settings.app_version,
                "env": settings.app_env,
                "checks": checks,
            },
        )

    @app.get(
        "/health/ready",
        tags=["health"],
        summary="Readiness probe — is the app ready to serve traffic?",
        response_model=dict,
    )
    async def health_ready() -> dict:
        """
        Kubernetes readiness probe.

        Returns 200 when the app has completed startup (DB connected,
        agents seeded, checkpointer up). Returns 503 during startup.
        """
        from fastapi.responses import JSONResponse

        # Minimal check — can we reach the database?
        try:
            from sqlalchemy import text
            from app.db.session import engine
            async with engine.connect() as conn:
                await conn.execute(text("SELECT 1"))
            db_ok = True
        except Exception:
            db_ok = False

        # Check checkpointer
        try:
            from app.orchestrator.checkpoint import get_checkpointer
            get_checkpointer()
            cp_ok = True
        except RuntimeError:
            cp_ok = False

        ready = db_ok and cp_ok

        return JSONResponse(
            status_code=status.HTTP_200_OK if ready else status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"ready": ready, "database": db_ok, "checkpointer": cp_ok},
        )

    @app.get(
        "/health/live",
        tags=["health"],
        summary="Liveness probe — is the app process alive?",
        response_model=dict,
    )
    async def health_live() -> dict:
        """
        Kubernetes liveness probe.

        Always returns 200 if the process is running. Kubernetes uses this
        to decide whether to restart the container (distinct from readiness).
        """
        return {"alive": True}


# ═══════════════════════════════════════════════════════════════════════════════
# GLOBAL EXCEPTION HANDLERS
# ═══════════════════════════════════════════════════════════════════════════════

def _register_exception_handlers(app: FastAPI) -> None:
    """Register global exception handlers for consistent error responses."""

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        """
        Catch-all for unhandled exceptions.

        In production: returns a generic 500 without leaking internals.
        In development: includes the full exception string for debugging.
        """
        settings = get_settings()
        logger.error(
            "unhandled_exception: %s %s — %s: %s",
            request.method,
            request.url.path,
            type(exc).__name__,
            exc,
            exc_info=True,
        )

        content: dict[str, Any] = {
            "error": "Internal server error",
            "code": "INTERNAL_ERROR",
        }
        if settings.app_env != "production":
            content["detail"] = f"{type(exc).__name__}: {exc}"

        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=content,
        )

    @app.exception_handler(status.HTTP_422_UNPROCESSABLE_ENTITY)
    async def validation_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        """Return structured validation errors."""
        from fastapi.exceptions import RequestValidationError
        if isinstance(exc, RequestValidationError):
            return JSONResponse(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                content={
                    "error": "Validation error",
                    "code": "VALIDATION_ERROR",
                    "detail": exc.errors(),
                },
            )
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={"error": str(exc), "code": "UNPROCESSABLE_ENTITY"},
        )


# ═══════════════════════════════════════════════════════════════════════════════
# MODULE-LEVEL APP SINGLETON
# ═══════════════════════════════════════════════════════════════════════════════

# Created once when the module is imported (by Uvicorn / Gunicorn).
# Tests should call create_app() directly so they get a fresh instance.
app = create_app()


# ═══════════════════════════════════════════════════════════════════════════════
# UVICORN ENTRYPOINT
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import uvicorn

    settings = get_settings()
    uvicorn.run(
        "app.main:app",
        host=settings.app_host,
        port=settings.app_port,
        reload=settings.app_env == "development",
        log_level=settings.log_level.lower(),
        access_log=False,    # We handle request logging in our middleware
        proxy_headers=True,  # Trust X-Forwarded-For from reverse proxies
        forwarded_allow_ips="*",
    )
