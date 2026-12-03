"""Add job_boards: the registry of watched job boards.

Until now the boards were hand-written settings (GREENHOUSE_BOARDS,
LEVER_SITES, ASHBY_BOARDS, WORKDAY_SITES), and nothing recorded when a board
was last read, whether it answered, how many postings it had, or whether its
token was still valid. Each board is now a row, unique on (provider, token),
with that bookkeeping beside it. The settings become a seed imported once
into this table (`personalos.persistence.job_boards.SqlJobBoardStore.seed`)
when the worker builds its job providers or `personalos.cli boards seed` runs.

A Workday row cannot be enabled until someone has acknowledged checking the
site's robots.txt and terms: that is a check constraint, not only a rule in
code.

Revision ID: 202612030001
Revises: 202611180001
Create Date: 2026-12-03

"""

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision = "202612030001"
down_revision = "202611180001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "job_boards",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("provider", sa.String(length=32), nullable=False),
        sa.Column("token", sa.String(length=255), nullable=False),
        sa.Column("company", sa.String(length=255), nullable=False),
        sa.Column("enabled", sa.Boolean(), nullable=False),
        sa.Column("crawl_interval_seconds", sa.Integer(), nullable=False),
        sa.Column("last_crawled_at", sa.DateTime(), nullable=True),
        sa.Column("last_status", sa.String(length=16), nullable=True),
        sa.Column("consecutive_failures", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("posting_count", sa.Integer(), nullable=True),
        sa.Column("etag", sa.String(length=255), nullable=True),
        sa.Column("added_by", sa.String(length=255), nullable=False),
        sa.Column("terms_acknowledged_by", sa.String(length=255), nullable=True),
        sa.Column("terms_acknowledged_at", sa.DateTime(), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.Column("updated_at", sa.DateTime(), nullable=False),
        sa.UniqueConstraint("provider", "token", name="uq_job_boards_provider_token"),
        sa.CheckConstraint(
            "provider IN ('greenhouse', 'lever', 'ashby', 'workday')",
            name="ck_job_boards_provider",
        ),
        sa.CheckConstraint(
            "provider <> 'workday' OR NOT enabled OR terms_acknowledged_at IS NOT NULL",
            name="ck_job_boards_workday_acknowledged",
        ),
        sa.CheckConstraint("consecutive_failures >= 0", name="ck_job_boards_failures"),
        sa.CheckConstraint("crawl_interval_seconds > 0", name="ck_job_boards_crawl_interval"),
    )
    op.create_index("ix_job_boards_enabled", "job_boards", ["enabled"])


def downgrade() -> None:
    op.drop_index("ix_job_boards_enabled", table_name="job_boards")
    op.drop_table("job_boards")
