"""Runs the actual Alembic migration chain against Postgres.

Every other test in this repo builds its schema with
`Base.metadata.create_all()` against SQLite (see e.g.
`tests/unit/test_pgvector_embedding_tables.py`), which never executes a
single line of `migrations/versions/*.py`. These tests are the only place
that does: they drive `alembic upgrade head` (and `downgrade`) against a
disposable Postgres database, the same way a real deployment would, so a
migration that is broken, out of order, or not idempotent fails here instead
of in production.

Skipped automatically when no Postgres is reachable at
`personalos.config.settings.database_url` (e.g. running `pytest` locally
without a database) -- CI provides one as a service container, see
`.github/workflows/ci.yml`.
"""

from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from alembic.script import ScriptDirectory
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.exc import OperationalError

from personalos.config import settings

REPO_ROOT = Path(__file__).resolve().parents[2]

EXPECTED_TABLES = {
    "users",
    "workflows",
    "workflow_runs",
    "workflow_steps",
    "workflow_leases",
    "checkpoints",
    "checkpoint_writes",
    "approvals",
    "job_postings",
    "candidate_profiles",
    "applications",
    "artifact_versions",
    "communication_events",
    "commitments",
    "tool_executions",
    "policy_decisions",
    "audit_events",
    "outbox_events",
    "consumed_events",
    "event_log",
    "application_status_view",
    "evidence_chunks",
    "job_posting_embeddings",
    "message_embeddings",
    "pending_checkpoints",
    "credentials",
    "documents",
    "job_boards",
    "posting_matches",
    "recommendations",
    "recommendation_decisions",
    "recommendation_outcomes",
}


def _alembic_config() -> Config:
    cfg = Config(str(REPO_ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(REPO_ROOT / "migrations"))
    return cfg


@pytest.fixture
def empty_database():
    """Reset `settings.database_url` to a blank `public` schema.

    Skips rather than fails when no Postgres is reachable, so the rest of
    the suite still runs on a machine without Docker.
    """
    engine = create_engine(settings.database_url)
    if engine.dialect.name != "postgresql":
        pytest.skip("Migration tests require a Postgres DATABASE_URL")
    try:
        with engine.connect():
            pass
    except OperationalError:
        pytest.skip(f"No reachable Postgres at {settings.database_url!r}")

    with engine.begin() as conn:
        conn.execute(text("DROP SCHEMA public CASCADE"))
        conn.execute(text("CREATE SCHEMA public"))

    yield engine
    engine.dispose()


def test_upgrade_head_from_empty_database(empty_database):
    """`alembic upgrade head` succeeds from a genuinely empty database."""
    command.upgrade(_alembic_config(), "head")

    inspector = inspect(empty_database)
    assert EXPECTED_TABLES <= set(inspector.get_table_names())

    with empty_database.connect() as conn:
        version = conn.execute(text("SELECT version_num FROM alembic_version")).scalar()
    script = ScriptDirectory.from_config(_alembic_config())
    assert version == script.get_current_head()


def test_upgrade_head_is_idempotent(empty_database):
    """Re-running `upgrade head` against a database already at head is a no-op."""
    cfg = _alembic_config()
    command.upgrade(cfg, "head")
    command.upgrade(cfg, "head")  # must not raise (e.g. "relation already exists")

    inspector = inspect(empty_database)
    assert EXPECTED_TABLES <= set(inspector.get_table_names())


def test_downgrade_and_reupgrade_round_trips(empty_database):
    """Every migration's `downgrade()` reverses its `upgrade()` cleanly.

    Exercises the one code path nothing else in the suite touches: the
    per-revision `downgrade()` functions, including the Postgres enum-type
    cleanup each does explicitly (see e.g. `202609090001`'s downgrade).
    """
    cfg = _alembic_config()
    command.upgrade(cfg, "head")
    command.downgrade(cfg, "base")

    inspector = inspect(empty_database)
    assert not (EXPECTED_TABLES & set(inspector.get_table_names()))

    command.upgrade(cfg, "head")
    inspector = inspect(empty_database)
    assert EXPECTED_TABLES <= set(inspector.get_table_names())


def test_posting_identity_migration_preserves_application_links(empty_database):
    """`202612070001` re-keys postings by identity, merging typo-fix duplicates,
    and every `applications.job_posting_id` still points at a posting afterwards."""
    cfg = _alembic_config()
    command.upgrade(cfg, "202612030002")
    user_a, user_b = "00000000-0000-0000-0000-00000000000a", "00000000-0000-0000-0000-00000000000b"
    first, duplicate, other = (
        "00000000-0000-0000-0000-000000000001",
        "00000000-0000-0000-0000-000000000002",
        "00000000-0000-0000-0000-000000000003",
    )
    with empty_database.begin() as conn:
        for user in (user_a, user_b):
            conn.execute(
                text("INSERT INTO users (id, created_at, updated_at) VALUES (:id, now(), now())"),
                {"id": user},
            )
        for posting_id, source_job_id, text_hash in (
            (first, "acme:1", "a" * 64),
            (duplicate, "acme:1", "b" * 64),
            (other, "acme:2", "c" * 64),
        ):
            conn.execute(
                text(
                    "INSERT INTO job_postings (id, source, source_job_id, title, company, "
                    "raw_json, normalized_json, description_hash, dedupe_key, discovered_at, "
                    "last_seen_at, created_at, updated_at) VALUES (:id, 'greenhouse', :sid, "
                    "'Backend Engineer', 'Acme', CAST(:raw AS json), CAST('{}' AS json), :hash, "
                    ":key, now(), now(), now(), now())"
                ),
                {
                    "id": posting_id,
                    "sid": source_job_id,
                    "raw": '{"board_token": "acme"}',
                    "hash": text_hash,
                    "key": f"acme|backend engineer|{text_hash}",
                },
            )
        links = {
            "00000000-0000-0000-0000-0000000000a1": (first, user_a),
            "00000000-0000-0000-0000-0000000000a2": (duplicate, user_b),
            "00000000-0000-0000-0000-0000000000a3": (other, user_a),
        }
        for application_id, (posting_id, user_id) in links.items():
            conn.execute(
                text(
                    "INSERT INTO applications (id, job_posting_id, user_id, created_at, "
                    "updated_at) VALUES (:id, :posting, :user, now(), now())"
                ),
                {"id": application_id, "posting": posting_id, "user": user_id},
            )

    command.upgrade(cfg, "head")

    with empty_database.connect() as conn:
        postings = {
            str(row.id): row
            for row in conn.execute(
                text("SELECT id, dedupe_key, board, content_version FROM job_postings")
            )
        }
        moved = dict(
            conn.execute(text("SELECT id::text, job_posting_id::text FROM applications")).all()
        )
    assert len(postings) == 2
    assert set(moved) == set(links)
    assert all(posting_id in postings for posting_id in moved.values())
    # Both applications on acme:1 now share its one row, at content version 2.
    merged = moved["00000000-0000-0000-0000-0000000000a1"]
    assert moved["00000000-0000-0000-0000-0000000000a2"] == merged
    assert postings[merged].dedupe_key == "id|greenhouse|acme|acme:1"
    assert (postings[merged].board, postings[merged].content_version) == ("acme", 2)
    assert moved["00000000-0000-0000-0000-0000000000a3"] == other
