"""`cli purge`: deletes exactly its scope, asks first, and leaves an audit entry without content."""

from uuid import uuid4

import pytest
from click.testing import CliRunner
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from personalos.domain.errors import NotFound
from personalos.domain.retention import PURGE_AUDIT_ACTION, PurgeScope
from personalos.persistence.models import (
    ApplicationModel,
    ApplicationStatusViewModel,
    ArtifactVersionModel,
    AuditEventModel,
    Base,
    CommitmentModel,
    CommunicationEventModel,
    ConsumedEventModel,
    CredentialModel,
    EventLogModel,
    EvidenceChunkModel,
    JobPostingModel,
    MessageEmbeddingModel,
    OutboxEventModel,
)
from personalos.persistence.purge import DataPurger
from tests.fixtures.data_lifecycle import ACTOR, CREDENTIAL_REF, seed_world


@pytest.fixture
def factory():
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )

    @event.listens_for(engine, "connect")
    def _foreign_keys(connection, _record):
        connection.execute("PRAGMA foreign_keys=ON")

    Base.metadata.create_all(engine)
    yield sessionmaker(autocommit=False, autoflush=False, bind=engine)
    engine.dispose()


@pytest.fixture
def world(factory):
    session = factory()
    try:
        return seed_world(session)
    finally:
        session.close()


def _count(factory, model, *conditions) -> int:
    session = factory()
    try:
        return session.query(model).filter(*conditions).count()
    finally:
        session.close()


def _purge_entries(factory) -> list[AuditEventModel]:
    session = factory()
    try:
        return session.query(AuditEventModel).filter_by(action=PURGE_AUDIT_ACTION).all()
    finally:
        session.close()


def _b_snapshot(factory, world) -> dict:
    """Everything belonging to application B."""
    b = world.application_b
    return {
        "application": _count(factory, ApplicationModel, ApplicationModel.id == b),
        "drafts": _count(factory, ArtifactVersionModel, ArtifactVersionModel.application_id == b),
        "messages": _count(
            factory, CommunicationEventModel, CommunicationEventModel.application_id == b
        ),
        "embeddings": _count(
            factory,
            MessageEmbeddingModel,
            MessageEmbeddingModel.communication_event_id == world.message_b,
        ),
    }


def test_purging_one_application_removes_its_data_and_leaves_the_other(factory, world):
    audit_before = _count(factory, AuditEventModel)
    b_before = _b_snapshot(factory, world)
    assert all(b_before.values())

    report = DataPurger(factory).purge(
        PurgeScope.APPLICATION,
        user_id=world.user_id,
        actor=ACTOR,
        application_id=world.application_a,
    )

    a = world.application_a
    assert _count(factory, ApplicationModel, ApplicationModel.id == a) == 0
    for model, column in (
        (ArtifactVersionModel, ArtifactVersionModel.application_id),
        (CommunicationEventModel, CommunicationEventModel.application_id),
        (CommitmentModel, CommitmentModel.application_id),
        (ApplicationStatusViewModel, ApplicationStatusViewModel.application_id),
        (EventLogModel, EventLogModel.aggregate_id),
    ):
        assert _count(factory, model, column == a) == 0, model.__tablename__
    assert (
        _count(
            factory,
            MessageEmbeddingModel,
            MessageEmbeddingModel.communication_event_id == world.message_a,
        )
        == 0
    )
    assert report.removed["applications"] == 1 and report.removed["artifact_versions"] == 7

    # The other application is untouched; so are the postings and the evidence.
    assert _b_snapshot(factory, world) == b_before
    assert _count(factory, JobPostingModel) == 2
    assert _count(factory, EvidenceChunkModel) == 4

    # The audit trail is kept, plus one entry that a purge happened -- and not what it held.
    assert _count(factory, AuditEventModel) == audit_before + 1
    (entry,) = _purge_entries(factory)
    assert entry.actor == ACTOR and entry.result == "success"
    assert entry.target_ref == "purge:application"
    assert str(world.application_a) not in entry.target_ref


def test_an_application_of_someone_else_is_not_found(factory, world):
    with pytest.raises(NotFound):
        DataPurger(factory).purge(
            PurgeScope.APPLICATION,
            user_id=uuid4(),
            actor="someone-else",
            application_id=world.application_a,
        )
    assert _count(factory, ApplicationModel) == 2
    assert _purge_entries(factory) == []


def test_purging_email_keeps_applications_and_non_email_drafts(factory, world):
    DataPurger(factory).purge(PurgeScope.EMAIL, user_id=world.user_id, actor=ACTOR)

    assert _count(factory, CommunicationEventModel) == 0
    assert _count(factory, CommitmentModel) == 0
    assert _count(factory, MessageEmbeddingModel) == 0
    assert (
        _count(
            factory, ArtifactVersionModel, ArtifactVersionModel.artifact_type == "recruiter_reply"
        )
        == 0
    )
    assert _count(factory, OutboxEventModel, OutboxEventModel.type.like("email.%")) == 0
    assert _count(factory, ConsumedEventModel, ConsumedEventModel.event_type.like("email.%")) == 0
    assert _count(factory, ApplicationModel) == 2
    assert (
        _count(factory, ArtifactVersionModel, ArtifactVersionModel.artifact_type == "resume") == 5
    )
    assert [entry.target_ref for entry in _purge_entries(factory)] == ["purge:email"]


def test_purging_everything_keeps_only_connection_references_and_the_purge_entry(factory, world):
    DataPurger(factory).purge(PurgeScope.ALL, user_id=world.user_id, actor=ACTOR)

    session = factory()
    try:
        non_empty = {
            table.name
            for table in Base.metadata.sorted_tables
            if session.execute(table.select().limit(1)).first() is not None
        }
        assert non_empty == {"credentials", "users", "audit_events"}
        assert [row.credential_ref for row in session.query(CredentialModel)] == [CREDENTIAL_REF]
        (entry,) = session.query(AuditEventModel).all()
        assert entry.action == PURGE_AUDIT_ACTION and entry.target_ref == "purge:all"
    finally:
        session.close()


def test_a_preview_changes_nothing(factory, world):
    preview = DataPurger(factory).preview(
        PurgeScope.APPLICATION, user_id=world.user_id, application_id=world.application_a
    )
    assert preview.dry_run and preview.removed["applications"] == 1
    assert _count(factory, ApplicationModel) == 2
    assert _purge_entries(factory) == []


@pytest.fixture
def cli_purger(factory, monkeypatch):
    import personalos.bootstrap as bootstrap

    monkeypatch.setattr(bootstrap, "build_data_purger", lambda: DataPurger(factory))


def test_cli_purge_asks_for_confirmation_and_stops_without_it(factory, world, cli_purger):
    from personalos.cli import cli

    result = CliRunner().invoke(
        cli,
        ["purge", "application", str(world.application_a), "--actor", ACTOR],
        input="no\n",
    )
    assert result.exit_code != 0
    assert "nothing was deleted" in result.output
    assert _count(factory, ApplicationModel) == 2
    assert _purge_entries(factory) == []


def test_cli_purge_of_one_application_with_confirmation(factory, world, cli_purger):
    from personalos.cli import cli

    result = CliRunner().invoke(
        cli,
        ["purge", "application", str(world.application_a), "--actor", ACTOR],
        input="purge application\n",
    )
    assert result.exit_code == 0, result.output
    assert _count(factory, ApplicationModel, ApplicationModel.id == world.application_a) == 0
    assert _count(factory, ApplicationModel, ApplicationModel.id == world.application_b) == 1
    (entry,) = _purge_entries(factory)
    assert entry.target_ref == "purge:application"
