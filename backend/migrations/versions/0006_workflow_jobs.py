"""Transactional workflow commands."""
from alembic import op
import sqlalchemy as sa

revision = "0006"
down_revision = "0005"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "workflow_jobs",
        sa.Column("project_id", sa.Uuid(), sa.ForeignKey("projects.id", ondelete="CASCADE"), primary_key=True),
        sa.Column("checkpoint_id", sa.String(64)),
        sa.Column("action", sa.String(32), nullable=False),
        sa.Column("alternative", sa.String(160)),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
    )
    op.execute("""
        INSERT INTO workflow_jobs (project_id, action)
        SELECT id, CASE WHEN status = 'SUBMITTED' THEN 'start' ELSE 'recover' END
        FROM projects WHERE status NOT IN ('COMPLETE', 'FAILED', 'CANCELLED', 'NEEDS_REVIEW')
    """)


def downgrade():
    op.drop_table("workflow_jobs")
