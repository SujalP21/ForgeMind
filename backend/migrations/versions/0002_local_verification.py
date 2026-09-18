"""Add local verification columns to projects table.

Revision ID: 0002
Revises: 0001
Create Date: 2026-08-10

Adds columns for the Local Verification Pipeline:
- local_url: Host-accessible URL of the locally-running app
- verification_mode: LOCAL or DEPLOYED
- browser_test_results: Structured Playwright E2E test results (JSONB)
"""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


# revision identifiers, used by Alembic.
revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "projects",
        sa.Column(
            "local_url",
            sa.Text(),
            nullable=True,
            comment="Host-accessible URL of the locally-running application",
        ),
    )
    op.add_column(
        "projects",
        sa.Column(
            "verification_mode",
            sa.String(20),
            nullable=True,
            comment="Verification mode: LOCAL or DEPLOYED",
        ),
    )
    op.add_column(
        "projects",
        sa.Column(
            "browser_test_results",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=True,
            comment="Structured browser E2E test results from Playwright verification",
        ),
    )


def downgrade() -> None:
    op.drop_column("projects", "browser_test_results")
    op.drop_column("projects", "verification_mode")
    op.drop_column("projects", "local_url")
