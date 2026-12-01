"""A seeded database for the backup, retention and purge tests.

One candidate with two applications and everything the data-lifecycle code
reads or removes: drafts (some superseded, one referenced by an action, some on
a submitted application), evidence (active, retired and cited, retired and
cited only by a draft that expires, retired recently), recruiter mail with a
commitment and an embedding, workflow runs with checkpoint history, progress
and lifecycle events, outbox and inbox rows in every state, and the audit
trail -- audit events, a policy decision, an approval, a tool execution -- plus
a credential *reference*.

`NOW` is the clock the tests run retention at. Every timestamp is relative to
it, so which rows have expired under the default policy is fixed:
`EXPECTED_DEFAULT_REMOVALS`.
"""

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from uuid import UUID, uuid4

from sqlalchemy.orm import Session

from personalos.domain.search_profiles import actor_user_id
from personalos.persistence.models import (
    EMBEDDING_DIMENSION,
    ApplicationModel,
    ApplicationStatusViewModel,
    ApprovalModel,
    ArtifactVersionModel,
    AuditEventModel,
    CheckpointModel,
    CheckpointWriteModel,
    CommitmentModel,
    CommunicationEventModel,
    ConsumedEventModel,
    CredentialModel,
    DocumentModel,
    EventLogModel,
    EvidenceChunkModel,
    JobPostingModel,
    MessageEmbeddingModel,
    OutboxEventModel,
    PolicyDecisionModel,
    ToolExecutionModel,
    UserModel,
    WorkflowModel,
    WorkflowRunModel,
)

NOW = datetime(2026, 11, 30, 12, 0, 0)
ACTOR = "api"
CREDENTIAL_REF = "cred://google/candidate@example.com"

#: Under the default policy at `NOW`: rows removed (or, for
#: communication_events, stripped of their text), per class and table.
EXPECTED_DEFAULT_REMOVALS = {
    "processed_events": {"outbox_events": 2, "consumed_events": 1},
    "workflow_history": {"event_log": 3, "checkpoints": 2, "checkpoint_writes": 2},
    "failed_payloads": {"outbox_events": 1, "checkpoints": 1, "checkpoint_writes": 1},
    "email_content": {"communication_events": 1, "message_embeddings": 1},
    "drafts": {"artifact_versions": 2},
    "retired_evidence": {"evidence_chunks": 1},
}

#: The audit trail, which retention never touches.
AUDIT_TABLES = (AuditEventModel, PolicyDecisionModel, ApprovalModel, ToolExecutionModel)


def days_ago(days: float) -> datetime:
    return NOW - timedelta(days=days)


def _vector(seed: float) -> list[float]:
    return [seed] + [0.0] * (EMBEDDING_DIMENSION - 1)


@dataclass
class World:
    """The ids the tests assert on."""

    user_id: UUID
    application_a: UUID
    application_b: UUID
    workflow_done: UUID
    workflow_running: UUID
    workflow_failed: UUID
    chunk_active: UUID
    chunk_retired_cited: UUID
    chunk_retired_by_expired_draft: UUID
    chunk_retired_recently: UUID
    resume_a_versions: list[UUID] = field(default_factory=list)
    cover_letter_a_versions: list[UUID] = field(default_factory=list)
    reply_a_versions: list[UUID] = field(default_factory=list)
    resume_b_versions: list[UUID] = field(default_factory=list)
    message_a: UUID | None = None
    message_b: UUID | None = None
    approval_hash: str = "a" * 64


def _evidence(*chunk_ids: UUID) -> list[dict]:
    return [{"type": "resume_section", "ref": str(chunk_id)} for chunk_id in chunk_ids]


def seed_world(session: Session) -> World:  # noqa: C901 - one long, flat recipe
    """Insert the world and commit it."""
    user_id = actor_user_id(ACTOR)
    session.add(UserModel(id=user_id, display_name=ACTOR, created_at=days_ago(300)))
    session.flush()

    postings = []
    for name in ("Acme", "Globex"):
        posting = JobPostingModel(
            source="fake",
            source_job_id=name.lower(),
            title="Engineer",
            company=name,
            description_hash=name.lower().ljust(64, "0"),
            dedupe_key=f"fake:{name.lower()}",
            raw_json={},
            normalized_json={},
        )
        session.add(posting)
        postings.append(posting)
    session.flush()

    application_a = ApplicationModel(
        job_posting_id=postings[0].id, user_id=user_id, status="preparing"
    )
    application_b = ApplicationModel(
        job_posting_id=postings[1].id,
        user_id=user_id,
        status="applied",
        applied_at=days_ago(150),
    )
    session.add_all([application_a, application_b])
    session.flush()

    # Evidence.
    document = DocumentModel(
        user_id=user_id,
        path="/resumes/resume.md",
        sha256="f" * 64,
        kind="markdown",
        embedding_model="hashing",
        embedding_version="1",
    )
    session.add(document)
    session.flush()

    def chunk(index: int, text: str, retired_days: float | None) -> EvidenceChunkModel:
        row = EvidenceChunkModel(
            user_id=user_id,
            document_id=document.id,
            source_type="resume",
            source_ref="resume.md",
            chunk_text=text,
            chunk_index=index,
            embedding=_vector(index + 1.0),
            embedding_model="hashing",
            embedding_version="1",
            retired_at=days_ago(retired_days) if retired_days is not None else None,
        )
        session.add(row)
        return row

    active = chunk(0, "Built the payments platform.", None)
    retired_cited = chunk(1, "Led the migration to Postgres.", 60)
    retired_by_expired = chunk(2, "Wrote the old billing system.", 60)
    retired_recently = chunk(3, "Mentored two interns.", 5)
    session.flush()

    world = World(
        user_id=user_id,
        application_a=application_a.id,
        application_b=application_b.id,
        workflow_done=uuid4(),
        workflow_running=uuid4(),
        workflow_failed=uuid4(),
        chunk_active=active.id,
        chunk_retired_cited=retired_cited.id,
        chunk_retired_by_expired_draft=retired_by_expired.id,
        chunk_retired_recently=retired_recently.id,
    )

    # Drafts.
    def draft(application_id, artifact_type, version, age_days, *cites) -> UUID:
        row = ArtifactVersionModel(
            application_id=application_id,
            artifact_type=artifact_type,
            version=version,
            content=f"{artifact_type} v{version}",
            evidence=_evidence(*cites),
            generated_by="test",
            created_at=days_ago(age_days),
            updated_at=days_ago(age_days),
        )
        session.add(row)
        session.flush()
        return row.id

    world.resume_a_versions = [
        draft(application_a.id, "resume", 1, 200, retired_by_expired.id),  # expires
        draft(application_a.id, "resume", 2, 190, active.id),  # expires
        draft(application_a.id, "resume", 3, 1, active.id, retired_cited.id),  # newest: kept
    ]
    world.cover_letter_a_versions = [
        draft(application_a.id, "cover_letter", 1, 200, active.id),  # referenced: kept
        draft(application_a.id, "cover_letter", 2, 1, active.id),
    ]
    world.reply_a_versions = [
        draft(application_a.id, "recruiter_reply", 1, 200, active.id),  # replies: kept
        draft(application_a.id, "recruiter_reply", 2, 100, active.id),
    ]
    world.resume_b_versions = [
        draft(application_b.id, "resume", 1, 200, active.id),  # submitted: kept
        draft(application_b.id, "resume", 2, 160, active.id),
    ]

    # Recruiter mail.
    message_a = CommunicationEventModel(
        application_id=application_a.id,
        classification="interview_invite",
        provider_message_id="msg-a",
        dedupe_key="gmail:msg-a",
        occurred_at=days_ago(40),
        metadata_json={
            "subject": "Interview at Acme",
            "from_address": "recruiter@acme.example",
            "summary": "Wants to schedule a call.",
            "thread_id": "thread-a",
            "requires_reply": True,
        },
        created_at=days_ago(40),
        updated_at=days_ago(40),
    )
    message_b = CommunicationEventModel(
        application_id=application_b.id,
        classification="recruiter_response",
        provider_message_id="msg-b",
        dedupe_key="gmail:msg-b",
        occurred_at=days_ago(2),
        metadata_json={"subject": "Thanks for applying", "thread_id": "thread-b"},
        created_at=days_ago(2),
        updated_at=days_ago(2),
    )
    session.add_all([message_a, message_b])
    session.flush()
    world.message_a, world.message_b = message_a.id, message_b.id
    session.add(
        CommitmentModel(
            communication_event_id=message_a.id,
            application_id=application_a.id,
            actor="user",
            action="Reply with availability",
            confidence=0.9,
            source_message_id="msg-a",
        )
    )
    session.add_all(
        [
            MessageEmbeddingModel(
                communication_event_id=message_a.id,
                embedding=_vector(0.5),
                embedding_model="hashing",
                created_at=days_ago(40),
            ),
            MessageEmbeddingModel(
                communication_event_id=message_b.id,
                embedding=_vector(0.25),
                embedding_model="hashing",
                created_at=days_ago(2),
            ),
        ]
    )

    # Workflows: one completed long ago, one still running, one failed long ago.
    session.add_all(
        [
            WorkflowModel(id=world.workflow_done, name="job_search"),
            WorkflowModel(id=world.workflow_running, name="job_search"),
            WorkflowModel(id=world.workflow_failed, name="job_search"),
        ]
    )
    session.flush()
    runs = {
        "thread-done": (world.workflow_done, "completed", 100, 4),
        "thread-running": (world.workflow_running, "running", 100, 4),
        "thread-failed": (world.workflow_failed, "failed", 100, 3),
    }
    for thread_id, (workflow_id, status, age, checkpoints) in runs.items():
        run = WorkflowRunModel(
            workflow_id=workflow_id,
            thread_id=thread_id,
            status=status,
            actor_id=ACTOR,
            created_at=days_ago(age),
            updated_at=days_ago(age),
        )
        session.add(run)
        session.flush()
        for index in range(checkpoints):
            checkpoint_id = f"1ef{index:05d}"
            session.add(
                CheckpointModel(
                    workflow_id=workflow_id,
                    workflow_run_id=run.id,
                    thread_id=thread_id,
                    checkpoint_ns="",
                    checkpoint_id=checkpoint_id,
                    checkpoint={"type": "json", "data": "e30="},
                    checkpoint_metadata={"step": index},
                    created_at=days_ago(age),
                )
            )
            session.add(
                CheckpointWriteModel(
                    thread_id=thread_id,
                    checkpoint_ns="",
                    checkpoint_id=checkpoint_id,
                    task_id=f"task-{index}",
                    idx=0,
                    channel="messages",
                    value={"type": "json", "data": "e30="},
                    created_at=days_ago(age),
                )
            )

    # Event log: progress of each workflow, and application A's lifecycle.
    for workflow_id, count in (
        (world.workflow_done, 3),
        (world.workflow_running, 1),
    ):
        for index in range(count):
            session.add(
                EventLogModel(
                    aggregate_type="workflow",
                    aggregate_id=workflow_id,
                    event_type="workflow.step_completed",
                    payload_json={"step": index},
                    occurred_at=days_ago(100),
                    created_at=days_ago(100),
                )
            )
    lifecycle = []
    for status in ("saved", "preparing"):
        event = EventLogModel(
            aggregate_type="application",
            aggregate_id=application_a.id,
            event_type="application.status_changed",
            payload_json={"to": status},
            occurred_at=days_ago(200),
            created_at=days_ago(200),
        )
        session.add(event)
        lifecycle.append(event)
    session.flush()
    session.add(
        ApplicationStatusViewModel(
            application_id=application_a.id, status="preparing", last_event_id=lifecycle[-1].id
        )
    )

    # Outbox and inbox.
    def outbox(
        kind, status, dedupe_key, *, age, dispatched_age=None, failed_age=None, payload=None
    ):
        session.add(
            OutboxEventModel(
                type=kind,
                payload_json=payload or {},
                dedupe_key=dedupe_key,
                status=status,
                created_at=days_ago(age),
                dispatched_at=days_ago(dispatched_age) if dispatched_age is not None else None,
                failed_at=days_ago(failed_age) if failed_age is not None else None,
                attempts=1,
            )
        )

    outbox(
        "email.received",
        "dispatched",
        "email:old-1",
        age=45,
        dispatched_age=44,
        payload={"user_id": str(user_id), "provider_message_id": "msg-a"},
    )
    outbox(
        "application.status_changed",
        "dispatched",
        "app:old-2",
        age=45,
        dispatched_age=44,
        payload={"application_id": str(application_a.id)},
    )
    outbox(
        "email.received",
        "dispatched",
        "email:new-3",
        age=2,
        dispatched_age=2,
        payload={"user_id": str(user_id), "provider_message_id": "msg-b"},
    )
    outbox(
        "application.status_changed",
        "pending",
        "app:pending-4",
        age=40,
        payload={"application_id": str(application_b.id)},
    )
    outbox(
        "email.received",
        "dead_letter",
        "email:dead-5",
        age=100,
        failed_age=99,
        payload={"user_id": str(user_id), "provider_message_id": "msg-z"},
    )
    for dedupe_key, event_type, age in (
        ("email:old-1", "email.received", 44),  # its outbox row expires: removed
        ("app:pending-4", "application.status_changed", 40),  # outbox row still there: kept
        ("email:new-3", "email.received", 2),  # recent: kept
    ):
        session.add(
            ConsumedEventModel(
                consumer="worker",
                dedupe_key=dedupe_key,
                event_id=uuid4(),
                event_type=event_type,
                consumed_at=days_ago(age),
            )
        )

    # The audit trail. The tool execution's receipt names cover letter v1.
    decision = PolicyDecisionModel(
        principal=ACTOR,
        workflow_id=world.workflow_done,
        tool="job_search.action.submit_application",
        args_hash="b" * 64,
        decision="require_approval",
        decided_at=days_ago(400),
    )
    session.add(decision)
    session.flush()
    execution = ToolExecutionModel(
        workflow_id=world.workflow_done,
        tool_name="job_search.action.submit_application",
        idempotency_key="submit-acme",
        status="completed",
        policy_decision_id=decision.id,
        receipt_json={
            "ok": True,
            "attachments": [str(world.cover_letter_a_versions[0])],
        },
        created_at=days_ago(400),
        updated_at=days_ago(400),
    )
    session.add(execution)
    session.add(
        ApprovalModel(
            action_hash=world.approval_hash,
            status="approved",
            decided_by=ACTOR,
            decided_at=days_ago(400),
            created_at=days_ago(400),
        )
    )
    session.flush()
    for action, age in (
        ("workflow.started", 400),
        ("action.approved", 400),
        ("action.executed", 2),
    ):
        session.add(
            AuditEventModel(
                actor=ACTOR,
                workflow_id=world.workflow_done,
                action=action,
                target_ref="https://jobs.example/acme",
                policy_decision="require_approval",
                policy_decision_id=decision.id,
                operation_id=execution.operation_id if action == "action.executed" else None,
                approval_ref=world.approval_hash,
                result="success",
                timestamp=days_ago(age),
            )
        )

    session.add(
        CredentialModel(
            user_id=user_id,
            provider="google",
            kind="oauth_refresh_token",
            credential_ref=CREDENTIAL_REF,
            scopes=["gmail.readonly"],
        )
    )
    session.commit()
    return world


def audit_counts(session: Session) -> dict[str, int]:
    """Rows in each audit-trail table."""
    return {model.__tablename__: session.query(model).count() for model in AUDIT_TABLES}


__all__ = [
    "ACTOR",
    "AUDIT_TABLES",
    "CREDENTIAL_REF",
    "EXPECTED_DEFAULT_REMOVALS",
    "NOW",
    "World",
    "audit_counts",
    "days_ago",
    "seed_world",
]
