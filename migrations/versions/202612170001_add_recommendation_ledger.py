"""Add the recommendation ledger: recommendations, decisions and outcomes.

Until now a recommendation lived only in the state of the run that made it,
and nothing linked an application's response, interview or rejection back to
the verdict that led to it. Three append-only tables:

- `recommendations`: one verdict (apply, maybe, skip, follow_up, reply,
  prep) with its score, components, reasoning summary, cited evidence ids,
  missing requirements and the scorer, profile and evidence versions it was
  made from. A correction is a new row naming the one it supersedes.
- `recommendation_decisions`: what the user did with it, and whether the
  approved action actually ran.
- `recommendation_outcomes`: what happened afterwards, taken from lifecycle
  transitions and recruiter mail or entered by hand.

`job_posting_id` and `application_id` are plain ids, not foreign keys, so
posting retention and an application purge are not blocked by the history.

Revision ID: 202612170001
Revises: 202612080001
Create Date: 2026-12-17

"""

import sqlalchemy as sa
from alembic import op

from personalos.persistence.models import GUID

# revision identifiers, used by Alembic.
revision = "202612170001"
down_revision = "202612080001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "recommendations",
        sa.Column("id", GUID(), primary_key=True),
        sa.Column("user_id", GUID(), sa.ForeignKey("users.id"), nullable=False),
        sa.Column("actor_id", sa.String(length=255), nullable=True),
        sa.Column("workflow_id", GUID(), nullable=True),
        sa.Column("job_posting_id", GUID(), nullable=True),
        sa.Column("application_id", GUID(), nullable=True),
        sa.Column("action_id", GUID(), nullable=True),
        sa.Column("subject_key", sa.String(length=255), nullable=False),
        sa.Column("kind", sa.String(length=16), nullable=False),
        sa.Column("band", sa.String(length=8), nullable=True),
        sa.Column("score", sa.Float(), nullable=True),
        sa.Column("components", sa.JSON(), nullable=False),
        sa.Column("reasoning_summary", sa.Text(), nullable=True),
        sa.Column("evidence_ids", sa.JSON(), nullable=False),
        sa.Column("missing_requirements", sa.JSON(), nullable=False),
        sa.Column("scorer_version", sa.String(length=100), nullable=True),
        sa.Column("profile_version", sa.Integer(), nullable=True),
        sa.Column("evidence_version", sa.String(length=64), nullable=True),
        sa.Column("model", sa.String(length=255), nullable=True),
        sa.Column("provider", sa.String(length=64), nullable=True),
        sa.Column("board", sa.String(length=255), nullable=True),
        sa.Column("source", sa.String(length=64), nullable=True),
        sa.Column("company", sa.String(length=255), nullable=True),
        sa.Column("supersedes_id", GUID(), sa.ForeignKey("recommendations.id"), nullable=True),
        sa.Column("correction_note", sa.Text(), nullable=True),
        sa.Column("dedupe_key", sa.String(length=64), nullable=False, unique=True),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.CheckConstraint(
            "kind IN ('apply', 'maybe', 'skip', 'follow_up', 'reply', 'prep')",
            name="ck_recommendations_kind",
        ),
        sa.CheckConstraint(
            "band IS NULL OR band IN ('APPLY', 'MAYBE', 'SKIP')",
            name="ck_recommendations_band",
        ),
    )
    op.create_index(
        "ix_recommendations_user_created_at", "recommendations", ["user_id", "created_at"]
    )
    op.create_index(
        "ix_recommendations_user_posting", "recommendations", ["user_id", "job_posting_id"]
    )
    op.create_index("ix_recommendations_application_id", "recommendations", ["application_id"])
    op.create_index("ix_recommendations_action_id", "recommendations", ["action_id"])
    op.create_index("ix_recommendations_supersedes_id", "recommendations", ["supersedes_id"])

    op.create_table(
        "recommendation_decisions",
        sa.Column("id", GUID(), primary_key=True),
        sa.Column("recommendation_id", GUID(), sa.ForeignKey("recommendations.id"), nullable=False),
        sa.Column("user_id", GUID(), sa.ForeignKey("users.id"), nullable=False),
        sa.Column("decision", sa.String(length=16), nullable=False),
        sa.Column("approval_id", GUID(), nullable=True),
        sa.Column("action_id", GUID(), nullable=True),
        sa.Column("executed", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("decided_by", sa.String(length=255), nullable=True),
        sa.Column("note", sa.Text(), nullable=True),
        sa.Column("dedupe_key", sa.String(length=255), nullable=False, unique=True),
        sa.Column("decided_at", sa.DateTime(), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.CheckConstraint(
            "decision IN ('accepted', 'rejected', 'ignored', 'expired')",
            name="ck_recommendation_decisions_decision",
        ),
    )
    op.create_index(
        "ix_recommendation_decisions_recommendation_id",
        "recommendation_decisions",
        ["recommendation_id"],
    )
    op.create_index("ix_recommendation_decisions_user_id", "recommendation_decisions", ["user_id"])

    op.create_table(
        "recommendation_outcomes",
        sa.Column("id", GUID(), primary_key=True),
        sa.Column("recommendation_id", GUID(), sa.ForeignKey("recommendations.id"), nullable=False),
        sa.Column("user_id", GUID(), sa.ForeignKey("users.id"), nullable=False),
        sa.Column("application_id", GUID(), nullable=True),
        sa.Column("outcome", sa.String(length=32), nullable=False),
        sa.Column("source", sa.String(length=32), nullable=False),
        sa.Column("source_ref", sa.String(length=255), nullable=True),
        sa.Column("note", sa.Text(), nullable=True),
        sa.Column("recorded_by", sa.String(length=255), nullable=True),
        sa.Column("dedupe_key", sa.String(length=255), nullable=False, unique=True),
        sa.Column("occurred_at", sa.DateTime(), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.CheckConstraint(
            "outcome IN ('application_submitted', 'recruiter_response', 'screen', 'interview', "
            "'offer', 'rejected', 'withdrawn', 'no_response')",
            name="ck_recommendation_outcomes_outcome",
        ),
        sa.CheckConstraint(
            "source IN ('lifecycle', 'recruiter_event', 'sweep', 'manual')",
            name="ck_recommendation_outcomes_source",
        ),
    )
    op.create_index(
        "ix_recommendation_outcomes_recommendation_id",
        "recommendation_outcomes",
        ["recommendation_id"],
    )
    op.create_index(
        "ix_recommendation_outcomes_application_id",
        "recommendation_outcomes",
        ["application_id"],
    )
    op.create_index("ix_recommendation_outcomes_user_id", "recommendation_outcomes", ["user_id"])


def downgrade() -> None:
    op.drop_index("ix_recommendation_outcomes_user_id", table_name="recommendation_outcomes")
    op.drop_index("ix_recommendation_outcomes_application_id", table_name="recommendation_outcomes")
    op.drop_index(
        "ix_recommendation_outcomes_recommendation_id", table_name="recommendation_outcomes"
    )
    op.drop_table("recommendation_outcomes")
    op.drop_index("ix_recommendation_decisions_user_id", table_name="recommendation_decisions")
    op.drop_index(
        "ix_recommendation_decisions_recommendation_id", table_name="recommendation_decisions"
    )
    op.drop_table("recommendation_decisions")
    op.drop_index("ix_recommendations_supersedes_id", table_name="recommendations")
    op.drop_index("ix_recommendations_action_id", table_name="recommendations")
    op.drop_index("ix_recommendations_application_id", table_name="recommendations")
    op.drop_index("ix_recommendations_user_posting", table_name="recommendations")
    op.drop_index("ix_recommendations_user_created_at", table_name="recommendations")
    op.drop_table("recommendations")
