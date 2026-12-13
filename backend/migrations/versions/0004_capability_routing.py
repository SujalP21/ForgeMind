"""Add capability-based routing columns to agent_definitions.

Revision ID: 0004
Revises: 0003_browser_status
Create Date: 2026-09-18

Non-destructive migration:
- Adds required_capabilities, routing_mode, preferred_tier columns
- Populates required_capabilities from existing agents (all get chat+structured_output)
- Does NOT drop model_preference or model_fallback (backward compat)
"""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import ARRAY


# revision identifiers
revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # Add new columns (non-destructive)
    op.add_column(
        "agent_definitions",
        sa.Column(
            "required_capabilities",
            ARRAY(sa.String(50)),
            nullable=True,
            server_default="{}",
            comment="Required LLM capabilities for this agent (e.g. chat, structured_output)",
        ),
    )
    op.add_column(
        "agent_definitions",
        sa.Column(
            "routing_mode",
            sa.String(50),
            nullable=True,
            server_default="auto",
            comment="Routing mode: auto, user_selected, capability_based",
        ),
    )
    op.add_column(
        "agent_definitions",
        sa.Column(
            "preferred_tier",
            sa.String(50),
            nullable=True,
            comment="Optional tier preference: flagship, standard, fast",
        ),
    )

    # Populate required_capabilities for all existing agents
    op.execute(
        "UPDATE agent_definitions "
        "SET required_capabilities = '{chat,structured_output}', "
        "    routing_mode = 'auto' "
        "WHERE required_capabilities IS NULL OR required_capabilities = '{}'"
    )


def downgrade() -> None:
    op.drop_column("agent_definitions", "preferred_tier")
    op.drop_column("agent_definitions", "routing_mode")
    op.drop_column("agent_definitions", "required_capabilities")
