"""Add browser_status column for verification classification

Revision ID: 0003
Revises: 0002
Create Date: 2026-08-11
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

# revision identifiers
revision: str = "0003"
down_revision: str | None = "0002"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "projects",
        sa.Column(
            "browser_status",
            sa.String(20),
            nullable=True,
            comment="Browser verification status: PASSED, UNVERIFIED, APP_FAILURE",
        ),
    )


def downgrade() -> None:
    op.drop_column("projects", "browser_status")
