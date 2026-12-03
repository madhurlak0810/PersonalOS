"""Add the columns the background crawl needs: board claims and posting last-seen times.

Discovery now runs in the worker (`apps.worker.discovery`) rather than inside
a Job Search run:

- `job_boards.crawl_started_at` is the crawl's claim on a board. It is set by
  a guarded UPDATE before the board is read and cleared when the crawl's
  result is written, so two workers never read one board at once even
  without Redis, and a claim left by a worker that died lapses after the
  crawl lease.
- `job_postings.last_seen_at` is when a crawl last listed the posting. A Job
  Search run reads the postings seen within its window instead of calling
  the boards live. Existing rows take their `discovered_at`, which is when
  they were last known to be listed.

Revision ID: 202612030002
Revises: 202612030001
Create Date: 2026-12-03

"""

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision = "202612030002"
down_revision = "202612030001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("job_boards") as batch:
        batch.add_column(sa.Column("crawl_started_at", sa.DateTime(), nullable=True))
    with op.batch_alter_table("job_postings") as batch:
        batch.add_column(sa.Column("last_seen_at", sa.DateTime(), nullable=True))
    op.execute("UPDATE job_postings SET last_seen_at = discovered_at WHERE last_seen_at IS NULL")
    op.create_index("ix_job_postings_last_seen_at", "job_postings", ["last_seen_at"])


def downgrade() -> None:
    op.drop_index("ix_job_postings_last_seen_at", table_name="job_postings")
    with op.batch_alter_table("job_postings") as batch:
        batch.drop_column("last_seen_at")
    with op.batch_alter_table("job_boards") as batch:
        batch.drop_column("crawl_started_at")
