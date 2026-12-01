"""Retention: removes what expired exactly once, and never the audit trail or cited evidence."""

import logging
from datetime import timedelta

import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from personalos.domain.retention import (
    EMAIL_CONTENT_REMOVED_KEY,
    RetentionClass,
    RetentionPolicy,
)
from personalos.persistence.models import (
    ApplicationModel,
    ArtifactVersionModel,
    Base,
    CheckpointModel,
    CommunicationEventModel,
    ConsumedEventModel,
    EventLogModel,
    EvidenceChunkModel,
    OutboxEventModel,
)
from personalos.persistence.retention import RetentionSweeper
from tests.fixtures.data_lifecycle import (
    EXPECTED_DEFAULT_REMOVALS,
    NOW,
    audit_counts,
    seed_world,
)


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


def sweeper(factory, policy: RetentionPolicy | None = None, *, now=NOW) -> RetentionSweeper:
    return RetentionSweeper(factory, policy, clock=lambda: now)


def test_running_retention_twice_removes_expired_rows_once(factory, world):
    first = sweeper(factory).sweep()
    assert first.as_dict()["removed"] == EXPECTED_DEFAULT_REMOVALS

    second = sweeper(factory).sweep()
    assert second.total == 0
    assert second.removed == {}


def test_retention_never_removes_audit_records(factory, world):
    session = factory()
    before = audit_counts(session)
    session.close()

    # Even with every class at one day, far past every audit row's age.
    aggressive = RetentionPolicy(days=dict.fromkeys(RetentionClass, 1))
    sweeper(factory, aggressive, now=NOW + timedelta(days=3650)).sweep()

    session = factory()
    try:
        assert audit_counts(session) == before
        assert all(count > 0 for count in before.values())
    finally:
        session.close()


def test_evidence_cited_by_a_retained_draft_is_kept(factory, world):
    sweeper(factory).sweep()
    session = factory()
    try:
        remaining = {row.id for row in session.query(EvidenceChunkModel)}
        assert world.chunk_retired_cited in remaining  # cited by resume v3
        assert world.chunk_active in remaining
        assert world.chunk_retired_recently in remaining  # retired, but not long enough
        assert (
            world.chunk_retired_by_expired_draft not in remaining
        )  # only an expired draft cited it

        # Every citation a remaining draft makes still resolves.
        cited = {
            item["ref"]
            for (evidence,) in session.query(ArtifactVersionModel.evidence)
            for item in evidence
        }
        assert cited <= {str(chunk_id) for chunk_id in remaining}
    finally:
        session.close()


def test_drafts_linked_to_actions_submissions_and_replies_are_kept(factory, world):
    sweeper(factory).sweep()
    session = factory()
    try:
        remaining = {row.id for row in session.query(ArtifactVersionModel)}
    finally:
        session.close()
    assert world.resume_a_versions[2] in remaining  # the newest version
    assert not {world.resume_a_versions[0], world.resume_a_versions[1]} & remaining
    assert world.cover_letter_a_versions[0] in remaining  # its id is in an execution's receipt
    assert set(world.resume_b_versions) <= remaining  # the application was submitted
    assert set(world.reply_a_versions) <= remaining  # replies may have been sent


def test_email_text_is_removed_and_the_message_id_kept(factory, world):
    sweeper(factory).sweep()
    session = factory()
    try:
        old = session.get(CommunicationEventModel, world.message_a)
        recent = session.get(CommunicationEventModel, world.message_b)
        assert old.provider_message_id == "msg-a"
        assert old.classification == "interview_invite"
        assert "subject" not in old.metadata_json and "summary" not in old.metadata_json
        assert "from_address" not in old.metadata_json
        assert old.metadata_json["thread_id"] == "thread-a"
        assert EMAIL_CONTENT_REMOVED_KEY in old.metadata_json
        assert recent.metadata_json["subject"] == "Thanks for applying"
    finally:
        session.close()


def test_application_history_and_live_work_are_kept(factory, world):
    sweeper(factory).sweep()
    session = factory()
    try:
        # Lifecycle events are the application's history: kept however old.
        assert (
            session.query(EventLogModel)
            .filter(EventLogModel.aggregate_id == world.application_a)
            .count()
            == 2
        )
        # A running workflow's progress is kept.
        assert (
            session.query(EventLogModel)
            .filter(EventLogModel.aggregate_id == world.workflow_running)
            .count()
            == 1
        )
        # A running thread keeps its checkpoint history; finished ones keep their newest two.
        per_thread = {
            thread: session.query(CheckpointModel).filter_by(thread_id=thread).count()
            for thread in ("thread-done", "thread-running", "thread-failed")
        }
        assert per_thread == {"thread-done": 2, "thread-running": 4, "thread-failed": 2}
        newest = {
            row.checkpoint_id
            for row in session.query(CheckpointModel).filter_by(thread_id="thread-done")
        }
        assert newest == {"1ef00003", "1ef00002"}
        # Undelivered events, and the inbox rows guarding them, are kept.
        assert session.query(OutboxEventModel).filter_by(status="pending").count() == 1
        assert session.query(ConsumedEventModel).filter_by(dedupe_key="app:pending-4").count() == 1
        assert session.query(ApplicationModel).count() == 2
    finally:
        session.close()


def test_a_dry_run_counts_and_changes_nothing(factory, world):
    report = sweeper(factory).run(dry_run=True)
    assert report.dry_run and report.total > 0
    again = sweeper(factory).run(dry_run=True)
    assert again.as_dict() == report.as_dict()


def test_zero_days_keeps_a_class_forever(factory, world):
    keep_drafts = RetentionPolicy(
        days={**dict.fromkeys(RetentionClass, 30), RetentionClass.DRAFTS: 0}
    )
    report = sweeper(factory, keep_drafts).sweep()
    assert RetentionClass.DRAFTS not in report.removed


def test_retention_logs_what_it_removed(factory, world, caplog):
    with caplog.at_level(logging.INFO, logger="personalos.persistence.retention"):
        sweeper(factory).sweep()
    (record,) = [r for r in caplog.records if r.getMessage().startswith("retention removed")]
    assert record.retention["removed"] == EXPECTED_DEFAULT_REMOVALS


def test_a_negative_retention_is_refused():
    with pytest.raises(ValueError):
        RetentionPolicy(days={RetentionClass.DRAFTS: -1})


def test_the_worker_schedules_retention(factory, monkeypatch):
    from apps.worker import main
    from personalos.config import settings

    monkeypatch.setattr(settings, "retention_enabled", True)
    monkeypatch.setattr(settings, "backup_schedule_enabled", False)
    names = {sweep.name for sweep in main.build_scheduler(factory, main.WorkerGraphs()).sweeps}
    assert "data_retention" in names and "database_backup" not in names

    monkeypatch.setattr(settings, "retention_enabled", False)
    names = {sweep.name for sweep in main.build_scheduler(factory, main.WorkerGraphs()).sweeps}
    assert "data_retention" not in names
