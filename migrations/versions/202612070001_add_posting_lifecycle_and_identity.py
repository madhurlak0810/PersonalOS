"""Posting identity, content versions, lifecycle, and incremental-crawl validators.

Until now a posting's row was keyed by a hash of its content (company, title,
description), so an employer fixing a typo minted a second row, and nothing
ever closed a posting. This migration:

- Adds to `job_postings`: `board`, `content_hash`, `content_version`,
  `source_version`, `missed_crawls`, `closed_at` and `cross_post_key`
  (see `JobPostingModel`), and to `job_boards`: `last_modified`.
- Re-keys every row by its identity, `(source, board, source_job_id)`
  (`personalos.domain.job_search.posting_identity_key`), stored in the same
  unique `dedupe_key` column. A row without a provider id keeps its content
  key.
- Collapses rows that turn out to be the same posting (the typo-fix
  duplicates) onto one survivor: the one most applications point to, then the
  most recently seen. Its `content_version` counts the distinct texts the
  group held. Every `applications.job_posting_id` pointing at a merged row is
  moved to the survivor -- unless that user already has an application on the
  survivor (`uq_applications_job_posting_user`), in which case the merged row
  is *kept*, closed, under a `legacy:<id>` key, so no application loses its
  posting. Merged rows' embeddings are dropped (the survivor has, or will be
  given, its own); `reembed` regenerates any that are missing.

`content_hash` stays `NULL` on existing rows: the next crawl adopts the
listed content silently rather than reporting every row as changed.

The data step (`rekey_postings`) is plain SQL through a connection, so it runs
on Postgres here and on SQLite in `tests/unit/test_posting_lifecycle.py`.

Revision ID: 202612070001
Revises: 202612030002
Create Date: 2026-12-07

"""

import json
from collections import defaultdict
from datetime import datetime
from typing import Any

import sqlalchemy as sa
from alembic import op

from personalos.domain.job_search import cross_post_key, posting_identity_key

# revision identifiers, used by Alembic.
revision = "202612070001"
down_revision = "202612030002"
branch_labels = None
depends_on = None

#: Payload keys a provider names its board under (as `DictPostingNormalizer` reads them).
_BOARD_KEYS = ("board_token", "board", "site")
#: Key prefix of a duplicate kept apart because merging it would drop an application.
_LEGACY_PREFIX = "legacy:"
#: Providers whose `source_job_id` is `<board>:<id>`.
_BOARD_PROVIDERS = frozenset({"greenhouse", "lever", "ashby", "workday"})


def upgrade() -> None:
    with op.batch_alter_table("job_postings") as batch:
        batch.add_column(sa.Column("board", sa.String(255), nullable=True))
        batch.add_column(sa.Column("content_hash", sa.String(64), nullable=True))
        batch.add_column(
            sa.Column("content_version", sa.Integer(), nullable=False, server_default="1")
        )
        batch.add_column(sa.Column("source_version", sa.String(255), nullable=True))
        batch.add_column(
            sa.Column("missed_crawls", sa.Integer(), nullable=False, server_default="0")
        )
        batch.add_column(sa.Column("closed_at", sa.DateTime(), nullable=True))
        batch.add_column(sa.Column("cross_post_key", sa.String(150), nullable=True))
    with op.batch_alter_table("job_boards") as batch:
        batch.add_column(sa.Column("last_modified", sa.String(255), nullable=True))

    rekey_postings(op.get_bind(), now=datetime.utcnow())

    op.create_index("ix_job_postings_source_board", "job_postings", ["source", "board"])
    op.create_index("ix_job_postings_cross_post_key", "job_postings", ["cross_post_key"])
    op.create_index("ix_job_postings_closed_at", "job_postings", ["closed_at"])


def downgrade() -> None:
    # Rows keep their identity keys: the content keys they replaced cannot be
    # rebuilt, and merged duplicates are not split again.
    op.drop_index("ix_job_postings_closed_at", table_name="job_postings")
    op.drop_index("ix_job_postings_cross_post_key", table_name="job_postings")
    op.drop_index("ix_job_postings_source_board", table_name="job_postings")
    with op.batch_alter_table("job_boards") as batch:
        batch.drop_column("last_modified")
    with op.batch_alter_table("job_postings") as batch:
        batch.drop_column("cross_post_key")
        batch.drop_column("closed_at")
        batch.drop_column("missed_crawls")
        batch.drop_column("source_version")
        batch.drop_column("content_version")
        batch.drop_column("content_hash")
        batch.drop_column("board")


# --- The data step ------------------------------------------------------------------


def rekey_postings(conn: Any, *, now: datetime) -> dict[str, int]:
    """Give every posting its board, identity key and cross-post key, merging duplicates.

    Returns counts (`rekeyed`, `merged`, `kept_legacy`, `applications_moved`)
    for the migration's log and its tests. Idempotent: a second run finds
    every row already keyed and no group to merge.
    """
    rows = (
        conn.execute(
            sa.text(
                "SELECT id, source, source_job_id, title, company, location, raw_json, "
                "dedupe_key, description_hash, content_version, last_seen_at, discovered_at "
                "FROM job_postings"
            )
        )
        .mappings()
        .all()
    )
    applications = (
        conn.execute(sa.text("SELECT id, job_posting_id, user_id FROM applications"))
        .mappings()
        .all()
    )
    apps_by_posting: dict[str, list[Any]] = defaultdict(list)
    for application in applications:
        apps_by_posting[str(application["job_posting_id"])].append(application)

    # A copy an earlier run kept apart (see below) stays as it is.
    rows = [row for row in rows if not str(row["dedupe_key"]).startswith(_LEGACY_PREFIX)]
    groups: dict[str, list[Any]] = defaultdict(list)
    planned: dict[str, dict[str, Any]] = {}
    for row in rows:
        board = _board(row)
        if row["source_job_id"]:
            key = posting_identity_key(row["source"], board, str(row["source_job_id"]))
        else:
            key = row["dedupe_key"]
        groups[key].append(row)
        planned[str(row["id"])] = {
            "board": board,
            "cross_post_key": cross_post_key(row["company"], row["title"], row["location"]),
        }

    counts = {"rekeyed": 0, "merged": 0, "kept_legacy": 0, "applications_moved": 0}
    # Free every key first, so re-keying one row cannot collide with another
    # row's old key mid-way through.
    for row in rows:
        conn.execute(
            sa.text("UPDATE job_postings SET dedupe_key = :tmp WHERE id = :id"),
            {"tmp": f"rekey:{row['id']}", "id": row["id"]},
        )
    for key, members in groups.items():
        survivor = max(
            members,
            key=lambda row: (
                len(apps_by_posting[str(row["id"])]),
                _sortable(row["last_seen_at"] or row["discovered_at"]),
                str(row["id"]),
            ),
        )
        survivor_id = str(survivor["id"])
        survivor_users = {str(app["user_id"]) for app in apps_by_posting[survivor_id]}
        # The texts the group held, or what an earlier run already counted.
        versions = max(
            len({row["description_hash"] for row in members}),
            *(int(row["content_version"] or 1) for row in members),
        )
        seen = [row["last_seen_at"] for row in members if row["last_seen_at"] is not None]
        found = [row["discovered_at"] for row in members if row["discovered_at"] is not None]
        conn.execute(
            sa.text(
                "UPDATE job_postings SET dedupe_key = :key, board = :board, "
                "cross_post_key = :cross, content_version = :versions, "
                "last_seen_at = :seen, discovered_at = :found WHERE id = :id"
            ),
            {
                "key": key,
                "board": planned[survivor_id]["board"],
                "cross": planned[survivor_id]["cross_post_key"],
                "versions": max(versions, 1),
                "seen": max(seen, key=_sortable) if seen else None,
                "found": min(found, key=_sortable) if found else survivor["discovered_at"],
                "id": survivor["id"],
            },
        )
        counts["rekeyed"] += 1
        for row in members:
            if str(row["id"]) != survivor_id:
                _merge(conn, row, survivor, apps_by_posting, survivor_users, planned, now, counts)
    return counts


def _merge(
    conn: Any,
    row: Any,
    survivor: Any,
    apps_by_posting: dict[str, list[Any]],
    survivor_users: set[str],
    planned: dict[str, dict[str, Any]],
    now: datetime,
    counts: dict[str, int],
) -> None:
    """Fold one duplicate into its group's survivor, moving its applications there.

    If the same user also applied to the survivor, that application cannot
    move (`uq_applications_job_posting_user`) and the duplicate is kept,
    closed, under a key of its own, so neither link is lost.
    """
    row_id = str(row["id"])
    blocked = False
    for application in apps_by_posting[row_id]:
        if str(application["user_id"]) in survivor_users:
            blocked = True
            continue
        conn.execute(
            sa.text("UPDATE applications SET job_posting_id = :to WHERE id = :id"),
            {"to": survivor["id"], "id": application["id"]},
        )
        survivor_users.add(str(application["user_id"]))
        counts["applications_moved"] += 1
    if blocked:
        conn.execute(
            sa.text(
                "UPDATE job_postings SET dedupe_key = :key, board = :board, "
                "cross_post_key = :cross, closed_at = :now WHERE id = :id"
            ),
            {
                "key": f"{_LEGACY_PREFIX}{row_id}",
                "board": planned[row_id]["board"],
                "cross": planned[row_id]["cross_post_key"],
                "now": now,
                "id": row["id"],
            },
        )
        counts["kept_legacy"] += 1
        return
    conn.execute(
        sa.text("DELETE FROM job_posting_embeddings WHERE job_posting_id = :id"),
        {"id": row["id"]},
    )
    conn.execute(sa.text("DELETE FROM job_postings WHERE id = :id"), {"id": row["id"]})
    counts["merged"] += 1


def _board(row: Any) -> str | None:
    """The board a stored posting was listed on: from its payload, else its id's prefix."""
    raw = row["raw_json"]
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            raw = None
    if isinstance(raw, dict):
        for key in _BOARD_KEYS:
            value = raw.get(key)
            if isinstance(value, str) and value.strip():
                return value[:255]
    # Every board adapter mints `<board>:<id>`; a payload predating the board
    # keys still carries its board there.
    source_job_id = row["source_job_id"]
    if row["source"] in _BOARD_PROVIDERS and source_job_id and ":" in str(source_job_id):
        return str(source_job_id).partition(":")[0][:255] or None
    return None


def _sortable(value: Any) -> str:
    """Datetimes (or SQLite's strings of them) in an order `max` and `min` agree on."""
    if value is None:
        return ""
    return value.isoformat() if isinstance(value, datetime) else str(value)
