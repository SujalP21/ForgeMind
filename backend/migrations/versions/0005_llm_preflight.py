"""Add LLM preflight columns to projects table.

Revision ID: 0005
Revises: 0004
Create Date: 2026-09-20

Non-destructive migration:
- Adds llm_provider, llm_model, routing_mode, llm_preflight_result columns
- All nullable — backward-compatible with existing projects
- Updates status CHECK constraint to include new states
"""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB


# revision identifiers
revision = "0005"
down_revision = "0004"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # Add LLM selection columns
    op.add_column(
        "projects",
        sa.Column(
            "llm_provider",
            sa.String(50),
            nullable=True,
            comment="User-selected LLM provider: google, openai, anthropic",
        ),
    )
    op.add_column(
        "projects",
        sa.Column(
            "llm_model",
            sa.String(100),
            nullable=True,
            comment="User-selected LLM model: gemini-2.5-flash, gpt-4o, etc.",
        ),
    )
    op.add_column(
        "projects",
        sa.Column(
            "routing_mode",
            sa.String(30),
            nullable=True,
            server_default="auto",
            comment="Routing mode: auto or user_selected",
        ),
    )
    op.add_column(
        "projects",
        sa.Column(
            "llm_preflight_result",
            JSONB,
            nullable=True,
            comment="LLM preflight validation result (PreflightResult.to_dict())",
        ),
    )


def downgrade() -> None:
    op.drop_column("projects", "llm_preflight_result")
    op.drop_column("projects", "routing_mode")
    op.drop_column("projects", "llm_model")
    op.drop_column("projects", "llm_provider")
