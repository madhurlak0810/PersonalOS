"""Back up a seeded PostgreSQL database, restore it into a fresh one, and compare.

The restore procedure in docs/BACKUP_AND_RETENTION.md, run for real: every
test makes its own scratch databases (`CREATE DATABASE`), so nothing here
touches the database the rest of the suite uses. A restore rebuilds the schema
from the migrations at the backup's revision, loads the rows, then migrates to
head -- so `test_a_backup_from_an_older_revision_is_migrated_to_head` is the
check that migrations apply cleanly to restored data.

Skipped when no PostgreSQL is reachable at DATABASE_URL; CI provides one.
"""

from uuid import uuid4

import pytest
from alembic.script import ScriptDirectory
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import NullPool

from personalos.config import settings
from personalos.domain.backups import BackupDecryptionFailed, RestoreTargetNotEmpty
from personalos.domain.credentials import CredentialRef, SecretValue
from personalos.domain.redaction import Redactor
from personalos.persistence.backups import (
    BackupService,
    _alembic_config,
    decode_backup_key,
    generate_backup_key,
    head_revision,
    migrate,
    open_plaintext,
)
from personalos.secrets.store import InMemorySecretStore
from tests.fixtures.data_lifecycle import CREDENTIAL_REF, seed_world

KEY = decode_backup_key(generate_backup_key())


@pytest.fixture(scope="module")
def admin_engine():
    engine = create_engine(settings.database_url, poolclass=NullPool, isolation_level="AUTOCOMMIT")
    if engine.dialect.name != "postgresql":
        pytest.skip("backup tests need a PostgreSQL DATABASE_URL")
    try:
        with engine.connect():
            pass
    except OperationalError:
        pytest.skip(f"No reachable Postgres at {settings.database_url!r}")
    yield engine
    engine.dispose()


@pytest.fixture
def scratch_database(admin_engine):
    """A factory of empty databases on the same server, dropped after the test."""
    created: list[str] = []

    def make() -> str:
        name = f"personalos_backup_{uuid4().hex[:12]}"
        with admin_engine.connect() as connection:
            connection.execute(text(f'CREATE DATABASE "{name}"'))
        created.append(name)
        return (
            make_url(settings.database_url).set(database=name).render_as_string(hide_password=False)
        )

    yield make
    for name in created:
        with admin_engine.connect() as connection:
            connection.execute(text(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))


def _engine(url: str):
    return create_engine(url, poolclass=NullPool)


@pytest.fixture
def seeded(scratch_database):
    """A database at head with the data-lifecycle world in it."""
    url = scratch_database()
    engine = _engine(url)
    try:
        migrate(engine, head_revision())
        session = sessionmaker(bind=engine)()
        try:
            world = seed_world(session)
        finally:
            session.close()
    finally:
        engine.dispose()
    return url, world


def table_counts(url: str) -> dict[str, int]:
    engine = _engine(url)
    try:
        tables = [t for t in inspect(engine).get_table_names() if t != "alembic_version"]
        with engine.connect() as connection:
            return {
                table: connection.execute(text(f'SELECT count(*) FROM "{table}"')).scalar_one()
                for table in tables
            }
    finally:
        engine.dispose()


def rows(url: str, query: str) -> list[tuple]:
    engine = _engine(url)
    try:
        with engine.connect() as connection:
            return [tuple(row) for row in connection.execute(text(query))]
    finally:
        engine.dispose()


#: Key records compared field by field between source and restored copy.
KEY_RECORDS = {
    "applications": "SELECT id, user_id, job_posting_id, status, applied_at FROM applications ORDER BY id",
    "evidence": (
        "SELECT id, chunk_text, retired_at, embedding::text FROM evidence_chunks ORDER BY id"
    ),
    "drafts": "SELECT id, application_id, artifact_type, version, evidence::text "
    "FROM artifact_versions ORDER BY id",
    "approvals": "SELECT id, action_hash, status, decided_by, decided_at FROM approvals ORDER BY id",
    "audit": "SELECT id, actor, action, target_ref, approval_ref, operation_id, result, timestamp "
    "FROM audit_events ORDER BY id",
    "credentials": "SELECT id, credential_ref, status FROM credentials ORDER BY id",
    "messages": "SELECT id, metadata_json::text FROM communication_events ORDER BY id",
}


def test_backup_then_restore_into_an_empty_database_reproduces_the_data(
    seeded, scratch_database, tmp_path
):
    source_url, world = seeded
    target_url = scratch_database()
    service = BackupService(source_url, tmp_path / "backups", lambda: KEY)

    created = service.create()
    report = service.restore(created.info.name, target_url=target_url)

    head = head_revision()
    assert report.from_revision == head and report.to_revision == head
    assert rows(target_url, "SELECT version_num FROM alembic_version") == [(head,)]

    source_counts = table_counts(source_url)
    assert table_counts(target_url) == source_counts
    for table in ("applications", "evidence_chunks", "approvals", "audit_events", "credentials"):
        assert source_counts[table] > 0, table

    for name, query in KEY_RECORDS.items():
        assert rows(target_url, query) == rows(source_url, query), name

    restored_apps = {row[0] for row in rows(target_url, "SELECT id FROM applications")}
    assert restored_apps == {world.application_a, world.application_b}


def test_a_backup_holds_credential_references_and_no_credential_material(seeded, tmp_path):
    source_url, _ = seeded
    # The refresh token lives in the secret store, never the database.
    token = "1//0gRefreshTokenValueThatMustNeverBeBackedUp-abcdefghijklmnop"
    store = InMemorySecretStore()
    store.put(CredentialRef.parse(CREDENTIAL_REF), SecretValue(token))
    redactor = Redactor()
    redactor.register_secret(token)

    service = BackupService(source_url, tmp_path / "backups", lambda: KEY, redactor=redactor)
    created = service.create()
    assert created.credential_findings == ()

    with open(created.info.path, "rb") as source:
        plaintext = open_plaintext(source, KEY).read()
    assert token.encode() not in plaintext
    assert CREDENTIAL_REF.encode() in plaintext  # the reference is backed up
    with open(created.info.path, "rb") as source:
        assert CREDENTIAL_REF.encode() not in source.read()  # ...encrypted

    # The scan is not vacuous: a token written straight into a row is found.
    engine = _engine(source_url)
    try:
        with engine.begin() as connection:
            connection.execute(
                text(
                    "INSERT INTO integration_health (provider, status, detail, reconnect_required, "
                    "consecutive_failures, updated_at) "
                    "VALUES ('google', 'degraded', :detail, true, 1, now())"
                ),
                {"detail": f"refused refresh_token={token}"},
            )
    finally:
        engine.dispose()
    leaked = service.create()
    assert [table for table, _ in leaked.credential_findings] == ["integration_health"]


def test_a_restore_refuses_a_database_that_is_not_empty_and_replaces_it_on_request(
    seeded, scratch_database, tmp_path
):
    source_url, _ = seeded
    target_url = scratch_database()
    target = _engine(target_url)
    try:
        migrate(target, head_revision())
    finally:
        target.dispose()

    service = BackupService(source_url, tmp_path / "backups", lambda: KEY)
    name = service.create().info.name
    with pytest.raises(RestoreTargetNotEmpty):
        service.restore(name, target_url=target_url)

    service.restore(name, target_url=target_url, replace=True)
    assert table_counts(target_url) == table_counts(source_url)
    # The database that was replaced was backed up first.
    assert len(service.list()) == 2


def test_a_damaged_backup_is_refused_before_the_target_is_touched(
    seeded, scratch_database, tmp_path
):
    source_url, _ = seeded
    service = BackupService(source_url, tmp_path / "backups", lambda: KEY)
    path = service.create().info.path
    with open(path, "r+b") as damaged:
        damaged.seek(-20, 2)
        byte = damaged.read(1)
        damaged.seek(-20, 2)
        damaged.write(bytes([byte[0] ^ 0xFF]))

    with pytest.raises(BackupDecryptionFailed):
        service.restore(path, target_url=source_url, replace=True)
    assert table_counts(source_url)["applications"] == 2


def test_a_backup_from_an_older_revision_is_migrated_to_head(scratch_database, tmp_path):
    """The migration check: rows from the previous revision survive `upgrade head`."""
    script = ScriptDirectory.from_config(_alembic_config())
    head = script.get_current_head()
    previous = script.get_revision(head).down_revision
    assert isinstance(previous, str), "the newest migration should have one parent"

    source_url = scratch_database()
    source = _engine(source_url)
    try:
        migrate(source, previous)
        with source.begin() as connection:
            connection.execute(
                text(
                    "INSERT INTO users (id, display_name, created_at, updated_at) "
                    "VALUES (:id, 'api', now(), now())"
                ),
                {"id": uuid4()},
            )
            connection.execute(
                text(
                    "INSERT INTO approvals (id, action_hash, status, created_at, updated_at) "
                    "VALUES (:id, :hash, 'approved', now(), now())"
                ),
                {"id": uuid4(), "hash": "c" * 64},
            )
    finally:
        source.dispose()

    target_url = scratch_database()
    service = BackupService(source_url, tmp_path / "backups", lambda: KEY)
    created = service.create()
    assert created.info.alembic_revision == previous

    report = service.restore(created.info.name, target_url=target_url)
    assert (report.from_revision, report.to_revision) == (previous, head)
    assert rows(target_url, "SELECT version_num FROM alembic_version") == [(head,)]
    assert rows(target_url, "SELECT action_hash, status FROM approvals") == [("c" * 64, "approved")]
    assert rows(target_url, "SELECT display_name FROM users") == [("api",)]
