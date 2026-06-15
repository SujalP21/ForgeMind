"""
Initial schema migration.

Revision ID: 0001
Revises:
Create Date: 2026-06-05

Creates:
    - pgvector extension
    - pg_trgm extension  (for fuzzy text search)
    - users
    - agent_definitions
    - projects
    - tasks
    - review_findings
    - project_costs
    - code_memories        (pgvector table)
    - All indexes from Appendix C
"""

from typing import Sequence, Union
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision: str = "0001"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # ─── Extensions ───────────────────────────────────────────────────────────
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.execute("CREATE EXTENSION IF NOT EXISTS pg_trgm")
    op.execute("CREATE EXTENSION IF NOT EXISTS pgcrypto")   # gen_random_uuid()

    # ─── users ────────────────────────────────────────────────────────────────
    op.create_table(
        "users",
        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            server_default=sa.text("gen_random_uuid()"),
            nullable=False,
        ),
        sa.Column("email",                    sa.String(255),  nullable=False),
        sa.Column("password_hash",            sa.String(255),  nullable=False),
        sa.Column("github_token_encrypted",   sa.Text(),       nullable=True),
        sa.Column("vercel_token_encrypted",   sa.Text(),       nullable=True),
        sa.Column("is_active",                sa.Boolean(),    server_default="true",  nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.PrimaryKeyConstraint("id", name="pk_users"),
        sa.UniqueConstraint("email", name="uq_users_email"),
        comment="Platform users with encrypted provider token storage",
    )
    op.create_index("idx_users_email",     "users", ["email"],     unique=True)
    op.create_index("idx_users_is_active", "users", ["is_active"])

    # ─── agent_definitions ────────────────────────────────────────────────────
    op.create_table(
        "agent_definitions",
        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            server_default=sa.text("gen_random_uuid()"),
            nullable=False,
        ),
        sa.Column("name",             sa.String(100),          nullable=False),
        sa.Column("role",             sa.String(60),           nullable=False),
        sa.Column("tier",             sa.Integer(),            server_default="2",    nullable=False),
        sa.Column("capabilities",     postgresql.ARRAY(sa.String()), server_default="{}", nullable=False),
        sa.Column("system_prompt",    sa.Text(),               nullable=False),
        sa.Column("prompt_version",   sa.Integer(),            server_default="1",    nullable=False),
        sa.Column("model_preference", sa.String(100),          nullable=True),
        sa.Column("model_fallback",   sa.String(100),          nullable=True),
        sa.Column("max_concurrency",  sa.Integer(),            server_default="3",    nullable=False),
        sa.Column("is_active",        sa.Boolean(),            server_default="true", nullable=False),
        sa.Column("is_council_member",sa.Boolean(),            server_default="false",nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.PrimaryKeyConstraint("id", name="pk_agent_definitions"),
        sa.UniqueConstraint("name",   name="uq_agent_definitions_name"),
        sa.CheckConstraint("max_concurrency > 0", name="ck_agents_concurrency_positive"),
        sa.CheckConstraint("prompt_version   > 0", name="ck_agents_prompt_version_positive"),
        sa.CheckConstraint("tier BETWEEN 1 AND 5", name="ck_agents_tier_range"),
        comment="Registry of all 13 agents with configuration and model routing",
    )
    op.create_index("idx_agents_role",       "agent_definitions", ["role"])
    op.create_index("idx_agents_tier",       "agent_definitions", ["tier"])
    op.create_index("idx_agents_is_active",  "agent_definitions", ["is_active"])
    op.create_index("idx_agents_is_council", "agent_definitions", ["is_council_member"])

    # ─── projects ─────────────────────────────────────────────────────────────
    op.create_table(
        "projects",
        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            server_default=sa.text("gen_random_uuid()"),
            nullable=False,
        ),
        sa.Column("user_id",                  postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("prompt",                   sa.Text(),       nullable=False),
        sa.Column("status",                   sa.String(50),   server_default="SUBMITTED", nullable=False),
        sa.Column("current_phase",            sa.String(50),   nullable=True),
        sa.Column("github_url",               sa.Text(),       nullable=True),
        sa.Column("deployment_url",           sa.Text(),       nullable=True),
        sa.Column("spec",                     postgresql.JSONB(), nullable=True),
        sa.Column("architecture",             postgresql.JSONB(), nullable=True),
        sa.Column("api_contract",             postgresql.JSONB(), nullable=True),
        sa.Column("file_tree",                postgresql.JSONB(), nullable=True),
        sa.Column("health_status",            postgresql.JSONB(), nullable=True),
        sa.Column("review_cycles",            sa.Integer(),    server_default="0",  nullable=False),
        sa.Column("debug_attempts",           sa.Integer(),    server_default="0",  nullable=False),
        sa.Column("post_deploy_fix_attempts", sa.Integer(),    server_default="0",  nullable=False),
        sa.Column("total_cost_usd",           sa.Numeric(10, 6), server_default="0", nullable=False),
        sa.Column("error_message",            sa.Text(),       nullable=True),
        sa.Column("completed_at",  sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at",    sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.Column("updated_at",    sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.PrimaryKeyConstraint("id", name="pk_projects"),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="CASCADE", name="fk_projects_user_id"),
        sa.CheckConstraint("review_cycles  >= 0", name="ck_projects_review_cycles_positive"),
        sa.CheckConstraint("debug_attempts >= 0", name="ck_projects_debug_attempts_positive"),
        sa.CheckConstraint("total_cost_usd >= 0", name="ck_projects_cost_positive"),
        comment="Tracks the full SDLC lifecycle for each user project",
    )
    op.create_index("idx_projects_user_id",    "projects", ["user_id"])
    op.create_index("idx_projects_status",     "projects", ["status"])
    op.create_index("idx_projects_created_at", "projects", ["created_at"])

    # ─── tasks ─────────────────────────────────────────────────────────────────
    op.create_table(
        "tasks",
        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            server_default=sa.text("gen_random_uuid()"),
            nullable=False,
        ),
        sa.Column("project_id",      postgresql.UUID(as_uuid=True),         nullable=False),
        sa.Column("agent_id",        postgresql.UUID(as_uuid=True),         nullable=True),
        sa.Column("parent_task_id",  postgresql.UUID(as_uuid=True),         nullable=True),
        # DAG dependency array — UUIDs of tasks that must complete before this one runs
        sa.Column("depends_on",      postgresql.ARRAY(postgresql.UUID(as_uuid=True)), server_default="{}", nullable=False),
        sa.Column("task_type",       sa.String(50),   nullable=False),
        sa.Column("status",          sa.String(50),   server_default="PENDING", nullable=False),
        sa.Column("attempt",         sa.Integer(),    server_default="1",        nullable=False),
        sa.Column("max_retries",     sa.Integer(),    server_default="3",        nullable=False),
        sa.Column("input_context",   postgresql.JSONB(), nullable=True),
        sa.Column("output",          postgresql.JSONB(), nullable=True),
        sa.Column("error",           sa.Text(),       nullable=True),
        sa.Column("created_at",      sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.Column("started_at",      sa.DateTime(timezone=True), nullable=True),
        sa.Column("completed_at",    sa.DateTime(timezone=True), nullable=True),
        sa.PrimaryKeyConstraint("id",          name="pk_tasks"),
        sa.ForeignKeyConstraint(["project_id"],     ["projects.id"],          ondelete="CASCADE",  name="fk_tasks_project_id"),
        sa.ForeignKeyConstraint(["agent_id"],       ["agent_definitions.id"], ondelete="SET NULL", name="fk_tasks_agent_id"),
        sa.ForeignKeyConstraint(["parent_task_id"], ["tasks.id"],             ondelete="SET NULL", name="fk_tasks_parent_task_id"),
        sa.CheckConstraint("attempt >= 1",           name="ck_tasks_attempt_positive"),
        sa.CheckConstraint("max_retries >= 0",       name="ck_tasks_max_retries_positive"),
        comment="Individual agent work units — one row per agent invocation",
    )
    op.create_index("idx_tasks_project_id",      "tasks", ["project_id"])
    op.create_index("idx_tasks_status",          "tasks", ["status"])
    op.create_index("idx_tasks_task_type",       "tasks", ["task_type"])
    op.create_index("idx_tasks_agent_id",        "tasks", ["agent_id"])
    # Composite indexes for most-common query shapes (fixes N+1 bitmap heap scans)
    op.create_index("idx_tasks_project_status",  "tasks", ["project_id", "status"])
    op.create_index("idx_tasks_project_created", "tasks", ["project_id", "created_at"])
    op.create_index("idx_tasks_project_type",    "tasks", ["project_id", "task_type"])

    # ─── review_findings ──────────────────────────────────────────────────────
    op.create_table(
        "review_findings",
        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            server_default=sa.text("gen_random_uuid()"),
            nullable=False,
        ),
        sa.Column("project_id",    postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("task_id",       postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("agent_name",    sa.String(100),  nullable=False),
        sa.Column("cycle",         sa.Integer(),    nullable=False),
        sa.Column("severity",      sa.String(20),   nullable=False),
        sa.Column("category",      sa.String(50),   nullable=True),
        sa.Column("file_path",     sa.Text(),       nullable=True),
        sa.Column("line_range",    postgresql.ARRAY(sa.Integer()), nullable=True),
        sa.Column("description",   sa.Text(),       nullable=False),
        sa.Column("suggested_fix", sa.Text(),       nullable=True),
        sa.Column("target_agent",  sa.String(50),   nullable=True),
        sa.Column("created_at",    sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.PrimaryKeyConstraint("id", name="pk_review_findings"),
        sa.ForeignKeyConstraint(["project_id"], ["projects.id"], ondelete="CASCADE", name="fk_findings_project_id"),
        sa.ForeignKeyConstraint(["task_id"],    ["tasks.id"],    ondelete="CASCADE", name="fk_findings_task_id"),
        comment="Review Council findings — drives consensus scoring and revision routing",
    )
    op.create_index("idx_findings_project_id",    "review_findings", ["project_id"])
    op.create_index("idx_findings_project_cycle", "review_findings", ["project_id", "cycle"])
    op.create_index("idx_findings_severity",      "review_findings", ["severity"])
    op.create_index("idx_findings_agent_name",    "review_findings", ["agent_name"])
    op.create_index("idx_findings_task_id",       "review_findings", ["task_id"])

    # ─── project_costs ────────────────────────────────────────────────────────
    op.create_table(
        "project_costs",
        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            server_default=sa.text("gen_random_uuid()"),
            nullable=False,
        ),
        sa.Column("project_id",        postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("task_id",           postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("agent_name",        sa.String(100),    nullable=False),
        sa.Column("model",             sa.String(100),    nullable=False),
        sa.Column("provider",          sa.String(50),     nullable=False),
        sa.Column("prompt_tokens",     sa.Integer(),      nullable=False),
        sa.Column("completion_tokens", sa.Integer(),      nullable=False),
        sa.Column("cost_usd",          sa.Numeric(10, 6), nullable=False),
        sa.Column("created_at",        sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.PrimaryKeyConstraint("id", name="pk_project_costs"),
        sa.ForeignKeyConstraint(["project_id"], ["projects.id"], ondelete="CASCADE",  name="fk_costs_project_id"),
        sa.ForeignKeyConstraint(["task_id"],    ["tasks.id"],    ondelete="SET NULL",  name="fk_costs_task_id"),
        sa.CheckConstraint("prompt_tokens     >= 0", name="ck_costs_prompt_tokens_positive"),
        sa.CheckConstraint("completion_tokens >= 0", name="ck_costs_completion_tokens_positive"),
        sa.CheckConstraint("cost_usd          >= 0", name="ck_costs_cost_positive"),
        comment="Per-call LLM cost accounting for all agent invocations",
    )
    op.create_index("idx_costs_project_id", "project_costs", ["project_id"])
    op.create_index("idx_costs_task_id",    "project_costs", ["task_id"])
    op.create_index("idx_costs_agent_name", "project_costs", ["agent_name"])
    op.create_index("idx_costs_model",      "project_costs", ["model"])
    op.create_index("idx_costs_provider",   "project_costs", ["provider"])
    op.create_index("idx_costs_created_at", "project_costs", ["created_at"])

    # ─── code_memories (pgvector) ───────────────────────────────────────────────
    op.create_table(
        "code_memories",
        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            server_default=sa.text("gen_random_uuid()"),
            nullable=False,
        ),
        # Intentionally no FK constraints: memories must outlive projects/agents.
        # Orphan cleanup is the responsibility of the consolidation job.
        sa.Column("project_id",   postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("agent_id",     postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("memory_type",  sa.String(50),     nullable=False),
        sa.Column("content",      sa.Text(),          nullable=False),
        sa.Column("metadata",     postgresql.JSONB(), server_default="{}", nullable=False),
        sa.Column("access_count", sa.Integer(),       server_default="0",  nullable=False),
        sa.Column("last_accessed",sa.DateTime(timezone=True), nullable=True),
        sa.Column("valid_until",  sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at",   sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.PrimaryKeyConstraint("id", name="pk_code_memories"),
        sa.CheckConstraint("access_count >= 0", name="ck_memories_access_count_positive"),
        comment="pgvector semantic memory — 1536-dim embeddings for cross-project learning",
    )

    # Add vector(1536) column natively — avoids the NULL USING expression bug.
    # Must be done after CREATE TABLE because SQLAlchemy sa.Column doesn’t accept
    # the pgvector type without the pgvector extension active at planning time.
    op.execute(
        "ALTER TABLE code_memories "
        "ADD COLUMN embedding vector(1536) NOT NULL "
        "DEFAULT array_fill(0, ARRAY[1536])::vector"
    )
    # Remove the fill default — application must supply real embeddings
    op.execute("ALTER TABLE code_memories ALTER COLUMN embedding DROP DEFAULT")

    # HNSW index with cosine operator class (vector_cosine_ops)
    # m=16, ef_construction=64 is the standard starting point for <1M rows
    op.execute("""
        CREATE INDEX idx_memories_embedding_cosine
        ON code_memories
        USING hnsw (embedding vector_cosine_ops)
        WITH (m = 16, ef_construction = 64)
    """)

    op.create_index("idx_memories_type",       "code_memories", ["memory_type"])
    op.create_index("idx_memories_project_id", "code_memories", ["project_id"])
    op.create_index("idx_memories_agent_id",   "code_memories", ["agent_id"])
    op.create_index("idx_memories_valid_until","code_memories", ["valid_until"])
    op.create_index("idx_memories_access",     "code_memories", ["access_count"])

    # ─── LangGraph checkpoint table ─────────────────────────────────────────────────────
    # Required by LangGraph AsyncPostgresSaver for graph state persistence.
    # Allows the graph to be resumed after Celery worker crashes or restarts.
    # Schema matches langgraph-checkpoint-postgres >= 2.0
    op.execute("""
        CREATE TABLE IF NOT EXISTS langgraph_checkpoints (
            thread_id        TEXT        NOT NULL,
            checkpoint_ns    TEXT        NOT NULL DEFAULT '',
            checkpoint_id    TEXT        NOT NULL,
            parent_checkpoint_id TEXT,
            type             TEXT,
            checkpoint       JSONB       NOT NULL,
            metadata         JSONB       NOT NULL DEFAULT '{}',
            created_at       TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id)
        )
    """)
    op.execute("""
        CREATE TABLE IF NOT EXISTS langgraph_writes (
            thread_id     TEXT    NOT NULL,
            checkpoint_ns TEXT    NOT NULL DEFAULT '',
            checkpoint_id TEXT    NOT NULL,
            task_id       TEXT    NOT NULL,
            idx           INTEGER NOT NULL,
            channel       TEXT    NOT NULL,
            type          TEXT,
            value         JSONB,
            PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id, task_id, idx)
        )
    """)
    op.execute("""
        CREATE INDEX IF NOT EXISTS idx_lg_checkpoints_thread
        ON langgraph_checkpoints (thread_id, checkpoint_ns)
    """)

    # ─── updated_at auto-update trigger ───────────────────────────────────────────────────
    op.execute("""
        CREATE OR REPLACE FUNCTION set_updated_at()
        RETURNS TRIGGER AS $$
        BEGIN
            NEW.updated_at = NOW();
            RETURN NEW;
        END;
        $$ LANGUAGE plpgsql;
    """)

    for table in ("users", "agent_definitions", "projects"):
        op.execute(f"""
            CREATE TRIGGER trg_{table}_updated_at
            BEFORE UPDATE ON {table}
            FOR EACH ROW EXECUTE FUNCTION set_updated_at();
        """)


def downgrade() -> None:
    # Drop triggers first (before tables they reference)
    for table in ("users", "agent_definitions", "projects"):
        op.execute(f"DROP TRIGGER IF EXISTS trg_{table}_updated_at ON {table}")
    op.execute("DROP FUNCTION IF EXISTS set_updated_at")

    # LangGraph tables
    op.execute("DROP TABLE IF EXISTS langgraph_writes")
    op.execute("DROP TABLE IF EXISTS langgraph_checkpoints")

    # Drop in strict reverse FK dependency order:
    # code_memories has no FKs — drop first
    op.drop_table("code_memories")
    # project_costs → projects + tasks
    op.drop_table("project_costs")
    # review_findings → projects + tasks
    op.drop_table("review_findings")
    # tasks → projects + agent_definitions
    op.drop_table("tasks")
    # projects → users
    op.drop_table("projects")
    # Now safe to drop both independent root tables
    op.drop_table("agent_definitions")
    op.drop_table("users")

    op.execute("DROP EXTENSION IF EXISTS vector")
    op.execute("DROP EXTENSION IF EXISTS pg_trgm")
    op.execute("DROP EXTENSION IF EXISTS pgcrypto")
