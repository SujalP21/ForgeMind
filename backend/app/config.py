"""
Application settings — all values loaded from environment variables.
Source of truth for every configurable value in the system.
"""

from functools import lru_cache
from typing import Literal
from uuid import UUID

from pydantic import Field, PostgresDsn, RedisDsn, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ─── Application ──────────────────────────────────────────────────────────
    app_name: str = "ForgeMind"
    app_version: str = "0.1.0"
    app_env: Literal["development", "testing", "production"] = "development"
    app_debug: bool = False
    app_host: str = "0.0.0.0"
    app_port: int = 8000

    # ─── Security ─────────────────────────────────────────────────────────────
    secret_key: str = Field(..., description="JWT signing secret — must be 32+ chars")
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = 60
    admin_user_ids: list[UUID] = Field(default_factory=list)
    refresh_token_expire_days: int = 30
    encryption_key: str = Field(..., description="Fernet key for token encryption (32-byte url-safe base64)")

    # ─── Database ─────────────────────────────────────────────────────────────
    database_url: str = Field(
        default="postgresql+asyncpg://platform:platform_secret@localhost:5432/forgemind",
        description="Async PostgreSQL URL (asyncpg driver)",
    )

    @property
    def database_url_sync(self) -> str:
        """Synchronous PostgreSQL URL — used by Alembic offline mode."""
        return self.database_url.replace("+asyncpg", "")

    # ─── Redis ────────────────────────────────────────────────────────────────
    redis_url: str = "redis://localhost:6379/0"

    # ─── Celery ───────────────────────────────────────────────────────────────
    celery_broker_url: str = "redis://localhost:6379/0"
    celery_result_backend: str = "redis://localhost:6379/1"

    # ─── LLM Providers ────────────────────────────────────────────────────────
    google_api_key: str = ""
    anthropic_api_key: str = ""
    openai_api_key: str = ""

    # LLM Routing — capability-based (no default model)
    default_routing_mode: str = "auto"  # auto | user_selected | capability_based

    # ─── GitHub ───────────────────────────────────────────────────────────────
    github_app_id: str = ""
    github_private_key: str = ""
    github_org: str = ""

    # ─── Vercel ───────────────────────────────────────────────────────────────
    vercel_team_id: str = ""

    # ─── Docker Sandbox ───────────────────────────────────────────────────────
    sandbox_workspace_volume: str = "project_workspaces"
    sandbox_image: str = "multi-agent-sandbox:latest"
    sandbox_workspace_root: str = "/tmp/projects"
    sandbox_timeout_seconds: int = 300          # Default / test execution
    sandbox_install_timeout_seconds: int = 360  # Dependency installation (safety net)
    sandbox_build_timeout_seconds: int = 180    # Production build
    sandbox_max_memory_mb: int = 512
    sandbox_max_cpu_percent: float = 50.0
    sandbox_network_name: str = "sandbox-net"   # Dedicated Docker network

    # ─── Orchestration Limits ─────────────────────────────────────────────────
    review_max_cycles: int = 3
    debug_max_attempts: int = 5
    post_deploy_max_fix_attempts: int = 2
    consensus_reject_threshold: float = 20.0

    # ─── Local Verification ──────────────────────────────────────────────────
    local_app_startup_timeout: int = 30          # Seconds to wait for app to start
    local_app_health_poll_interval: float = 1.0  # Seconds between health polls
    local_app_ttl_seconds: int = 1800            # 30 min container TTL
    browser_test_timeout: int = 60               # Playwright timeout per test (seconds)
    browser_image: str = "forgemind-browser:latest"

    # ─── Memory (pgvector) ────────────────────────────────────────────────────
    memory_top_k: int = 5
    memory_similarity_threshold: float = 0.70
    memory_dedup_threshold: float = 0.95
    memory_staleness_days: int = 90

    # ─── Rate Limiting ────────────────────────────────────────────────────────
    rate_limit_per_minute: int = 60

    # ─── CORS ─────────────────────────────────────────────────────────────────
    allowed_origins: list[str] = ["http://localhost:3000"]

    # ─── Observability ────────────────────────────────────────────────────────
    log_level: str = "INFO"
    log_json: bool = True


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """
    Cached settings instance — loaded once at startup.
    Call get_settings.cache_clear() in tests to reset.
    """
    return Settings()
