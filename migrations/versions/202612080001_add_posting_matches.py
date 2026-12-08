"""Add posting_matches: tracked alignment of postings against each candidate.

Until now a match lived only in the state of the Job Search run that scored
it. This table keeps one row per posting, candidate and set of inputs --
`(user_id, job_posting_id, profile_version, evidence_version,
scorer_version)` -- written by the match consumer as postings are discovered
and change (`apps.worker.event_routing.PostingMatchHandler`), and read by
`GET /v1/postings/matches`, the `postings.matched` digest and Job Search runs.

Also adds `job_posting_embeddings.content_hash`: which content of the posting
a vector was embedded from, so the similarity feature can tell a stale vector
from a current one. Existing vectors keep `NULL` and are re-embedded the first
time similarity reads them.

Revision ID: 202612080001
Revises: 202612070001
Create Date: 2026-12-08

"""

import sqlalchemy as sa
from alembic import op

from personalos.persistence.models import GUID

# revision identifiers, used by Alembic.
revision = "202612080001"
down_revision = "202612070001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "job_posting_embeddings", sa.Column("content_hash", sa.String(length=64), nullable=True)
    )
    op.create_table(
        "posting_matches",
        sa.Column("id", GUID(), primary_key=True),
        sa.Column("user_id", GUID(), sa.ForeignKey("users.id"), nullable=False),
        sa.Column("job_posting_id", GUID(), sa.ForeignKey("job_postings.id"), nullable=False),
        sa.Column("profile_version", sa.Integer(), nullable=False),
        sa.Column("evidence_version", sa.String(length=64), nullable=False),
        sa.Column("scorer_version", sa.String(length=100), nullable=False),
        sa.Column("content_hash", sa.String(length=64), nullable=True),
        sa.Column("content_version", sa.Integer(), nullable=False, server_default="1"),
        sa.Column("extractor_version", sa.String(length=100), nullable=True),
        sa.Column("score", sa.Float(), nullable=False),
        sa.Column("weighted_score", sa.Float(), nullable=False),
        sa.Column("recommendation", sa.String(length=8), nullable=False),
        sa.Column("components", sa.JSON(), nullable=False),
        sa.Column("weights", sa.JSON(), nullable=False),
        sa.Column("matched_requirements", sa.JSON(), nullable=False),
        sa.Column("missing_requirements", sa.JSON(), nullable=False),
        sa.Column("similarity_evidence", sa.JSON(), nullable=False),
        sa.Column("match_json", sa.JSON(), nullable=False),
        sa.Column("current", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column("closed_at", sa.DateTime(), nullable=True),
        sa.Column("digested_at", sa.DateTime(), nullable=True),
        sa.Column("scored_at", sa.DateTime(), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.Column("updated_at", sa.DateTime(), nullable=False),
        sa.UniqueConstraint(
            "user_id",
            "job_posting_id",
            "profile_version",
            "evidence_version",
            "scorer_version",
            name="uq_posting_matches_inputs",
        ),
        sa.CheckConstraint(
            "recommendation IN ('APPLY', 'MAYBE', 'SKIP')",
            name="ck_posting_matches_recommendation",
        ),
    )
    op.create_index(
        "ix_posting_matches_user_current",
        "posting_matches",
        ["user_id", "current", "recommendation"],
    )
    op.create_index("ix_posting_matches_job_posting_id", "posting_matches", ["job_posting_id"])
    op.create_index(
        "ix_posting_matches_user_scored_at", "posting_matches", ["user_id", "scored_at"]
    )


def downgrade() -> None:
    op.drop_index("ix_posting_matches_user_scored_at", table_name="posting_matches")
    op.drop_index("ix_posting_matches_job_posting_id", table_name="posting_matches")
    op.drop_index("ix_posting_matches_user_current", table_name="posting_matches")
    op.drop_table("posting_matches")
    op.drop_column("job_posting_embeddings", "content_hash")
