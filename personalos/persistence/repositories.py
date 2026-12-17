"""Repository pattern for data access."""

import math
from collections.abc import Sequence
from datetime import datetime, timedelta
from typing import Any
from uuid import UUID, uuid4

from sqlalchemy import and_, or_
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from personalos.domain.context import ExecutionContext
from personalos.domain.credentials import CredentialKind, CredentialRef
from personalos.domain.models import (
    APPLICATION_AGGREGATE_TYPE,
    APPLICATION_STATUS_CHANGED_EVENT,
    ApplicationStatus,
    ApplicationTransitionConflict,
    Job,
    JobStatus,
    OperationRecord,
    OperationStatus,
    OutboxEventStatus,
    ToolExecutionStatus,
    resume_status_after,
    validate_application_status_transition,
    validate_evidence_links,
)
from personalos.domain.ownership import Access, owner_of
from personalos.domain.redaction import redact, redact_text
from personalos.persistence.models import (
    ApplicationModel,
    ApplicationStatusViewModel,
    ArtifactVersionModel,
    AuditEventModel,
    CandidateProfileModel,
    CheckpointModel,
    CommunicationEventModel,
    CredentialModel,
    EventLogModel,
    EvidenceChunkModel,
    JobModel,
    JobPostingEmbeddingModel,
    JobPostingModel,
    MessageEmbeddingModel,
    OperationModel,
    OutboxEventModel,
    PolicyDecisionModel,
    ToolExecutionModel,
    WorkflowModel,
    WorkflowRunModel,
)
from personalos.persistence.recommendations import stage_status_outcome


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    """Cosine similarity between two equal-length vectors, in [-1, 1].

    The non-Postgres fallback for nearest-neighbor search: on SQLite (see
    `personalos.persistence.models.Vector`) there is no `<=>` operator to
    push this into the database, so candidate rows are scored in Python
    instead. Returns 0.0 for a zero vector rather than dividing by zero.
    """
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


class JobRepository:
    """Repository for Job persistence."""

    def __init__(self, session: Session):
        """Initialize with database session."""
        self.session = session

    def create(self, job: Job) -> Job:
        """Create a new job."""
        db_job = JobModel(
            id=job.id,
            title=job.title,
            description=job.description,
            status=job.status.value,
            keywords=job.keywords,
            locations=job.locations,
            salary_min=job.salary_min,
            salary_max=job.salary_max,
            job_type=job.job_type,
            # The column is `job_metadata`: `metadata` is reserved by
            # SQLAlchemy's declarative base and never reaches the database.
            job_metadata=job.metadata,
            workflow_id=job.context.workflow_id,
            run_id=job.context.run_id,
            correlation_id=job.context.correlation_id,
            actor_id=job.context.actor_id,
        )
        self.session.add(db_job)
        self.session.commit()
        return self._to_domain(db_job)

    def get_by_id(self, job_id: UUID) -> Job | None:
        """Get job by ID."""
        db_job = self.session.query(JobModel).filter(JobModel.id == job_id).first()
        return self._to_domain(db_job) if db_job else None

    def get_all(self) -> list[Job]:
        """Get all jobs."""
        db_jobs = self.session.query(JobModel).all()
        return [self._to_domain(db_job) for db_job in db_jobs]

    def update(self, job: Job) -> Job:
        """Update an existing job."""
        db_job = self.session.query(JobModel).filter(JobModel.id == job.id).first()
        if not db_job:
            raise ValueError(f"Job {job.id} not found")

        db_job.title = job.title
        db_job.description = job.description
        db_job.status = job.status.value
        db_job.keywords = job.keywords
        db_job.locations = job.locations
        db_job.salary_min = job.salary_min
        db_job.salary_max = job.salary_max
        db_job.job_type = job.job_type
        db_job.results_count = job.results_count
        db_job.results = job.results
        db_job.error_code = job.error_code
        db_job.error_message = job.error_message
        db_job.job_metadata = job.metadata
        db_job.started_at = job.started_at
        db_job.completed_at = job.completed_at
        db_job.updated_at = job.updated_at

        self.session.commit()
        return self._to_domain(db_job)

    def delete(self, job_id: UUID) -> bool:
        """Delete a job."""
        db_job = self.session.query(JobModel).filter(JobModel.id == job_id).first()
        if not db_job:
            return False
        self.session.delete(db_job)
        self.session.commit()
        return True

    @staticmethod
    def _to_domain(db_job: JobModel) -> Job:
        """Convert ORM model to domain model."""
        return Job(
            id=db_job.id,
            title=db_job.title,
            description=db_job.description,
            status=JobStatus(db_job.status),
            keywords=db_job.keywords or [],
            locations=db_job.locations or [],
            salary_min=db_job.salary_min,
            salary_max=db_job.salary_max,
            job_type=db_job.job_type,
            results_count=int(db_job.results_count) if db_job.results_count else 0,
            results=db_job.results or {},
            error_code=db_job.error_code,
            error_message=db_job.error_message,
            metadata=db_job.job_metadata or {},
            created_at=db_job.created_at,
            updated_at=db_job.updated_at,
            started_at=db_job.started_at,
            completed_at=db_job.completed_at,
            context=ExecutionContext(
                workflow_id=db_job.workflow_id,
                run_id=db_job.run_id,
                correlation_id=db_job.correlation_id,
                actor_id=db_job.actor_id,
            ),
        )


class OperationRepository:
    """Repository for the mutating-operation log.

    Backs idempotency: every mutating action claims its idempotency key here
    before running, and records the outcome afterwards.
    """

    def __init__(self, session: Session):
        """Initialize with database session."""
        self.session = session

    def get_by_key(self, idempotency_key: str) -> OperationRecord | None:
        """Get the operation recorded under an idempotency key, if any."""
        db_op = self._row_for_key(idempotency_key)
        return self._to_domain(db_op) if db_op else None

    def claim(
        self,
        idempotency_key: str,
        operation: str,
        request_fingerprint: str,
    ) -> tuple[OperationRecord, bool]:
        """Claim an idempotency key for execution.

        Returns (record, claimed). When `claimed` is True the caller owns the
        operation and must run the side effect, then call `complete` or `fail`.
        When False, the record already exists — it is either completed (replay
        its result), still in progress (a concurrent attempt owns it), or the
        fingerprint differs (the caller must reject the request).

        A previously failed operation is re-claimed so retries can proceed.
        """
        existing = self._row_for_key(idempotency_key)

        if existing is None:
            db_op = OperationModel(
                idempotency_key=idempotency_key,
                operation=operation,
                request_fingerprint=request_fingerprint,
                status=OperationStatus.IN_PROGRESS.value,
                attempts=1,
            )
            self.session.add(db_op)
            try:
                self.session.commit()
            except IntegrityError:
                # Lost the insert race: another attempt claimed this key first.
                self.session.rollback()
                winner = self._row_for_key(idempotency_key)
                if winner is None:  # pragma: no cover - unique violation implies a row
                    raise
                return self._to_domain(winner), False
            return self._to_domain(db_op), True

        # A recorded failure is retryable; flip it back to in_progress only if
        # it is still failed and the request is unchanged, so a concurrent retry
        # cannot double-claim it and a key reused for a different request is
        # left untouched for the caller to reject.
        if (
            existing.status == OperationStatus.FAILED.value
            and existing.request_fingerprint == request_fingerprint
        ):
            updated = (
                self.session.query(OperationModel)
                .filter(
                    OperationModel.idempotency_key == idempotency_key,
                    OperationModel.status == OperationStatus.FAILED.value,
                    OperationModel.request_fingerprint == request_fingerprint,
                )
                .update(
                    {
                        OperationModel.status: OperationStatus.IN_PROGRESS.value,
                        OperationModel.attempts: OperationModel.attempts + 1,
                        OperationModel.error: None,
                        OperationModel.updated_at: datetime.utcnow(),
                    },
                    synchronize_session=False,
                )
            )
            self.session.commit()
            self.session.refresh(existing)
            return self._to_domain(existing), updated == 1

        return self._to_domain(existing), False

    def complete(self, idempotency_key: str, result: Any) -> OperationRecord:
        """Record a successful outcome so future retries replay it."""
        db_op = self._require_row(idempotency_key)
        now = datetime.utcnow()
        db_op.status = OperationStatus.COMPLETED.value
        db_op.result = redact(result)
        db_op.error = None
        db_op.updated_at = now
        db_op.completed_at = now
        self.session.commit()
        return self._to_domain(db_op)

    def fail(self, idempotency_key: str, error: str) -> OperationRecord:
        """Record a failed outcome, leaving the key available for retry."""
        db_op = self._require_row(idempotency_key)
        db_op.status = OperationStatus.FAILED.value
        db_op.error = redact_text(error) if error else error
        db_op.updated_at = datetime.utcnow()
        self.session.commit()
        return self._to_domain(db_op)

    def _row_for_key(self, idempotency_key: str) -> OperationModel | None:
        return (
            self.session.query(OperationModel)
            .filter(OperationModel.idempotency_key == idempotency_key)
            .first()
        )

    def _require_row(self, idempotency_key: str) -> OperationModel:
        db_op = self._row_for_key(idempotency_key)
        if not db_op:
            raise ValueError(f"Operation '{idempotency_key}' not found")
        return db_op

    @staticmethod
    def _to_domain(db_op: OperationModel) -> OperationRecord:
        """Convert ORM model to domain model."""
        return OperationRecord(
            id=db_op.id,
            idempotency_key=db_op.idempotency_key,
            operation=db_op.operation,
            request_fingerprint=db_op.request_fingerprint,
            status=OperationStatus(db_op.status),
            result=db_op.result,
            error=db_op.error,
            attempts=db_op.attempts,
            created_at=db_op.created_at,
            updated_at=db_op.updated_at,
            completed_at=db_op.completed_at,
        )


class WorkflowRepository:
    """Repository for workflow definitions."""

    def __init__(self, session: Session):
        """Initialize with database session."""
        self.session = session

    def create(self, *, name: str, description: str | None = None) -> WorkflowModel:
        """Create a new workflow definition."""
        db_workflow = WorkflowModel(name=name, description=description)
        self.session.add(db_workflow)
        self.session.commit()
        return db_workflow

    def get_by_id(self, workflow_id: UUID) -> WorkflowModel | None:
        """Get a workflow definition by ID."""
        return self.session.query(WorkflowModel).filter(WorkflowModel.id == workflow_id).first()


class WorkflowRunRepository:
    """Repository for workflow run persistence.

    A run is one execution attempt of a workflow, identified by the
    `thread_id` its checkpoints are keyed by.
    """

    def __init__(self, session: Session):
        """Initialize with database session."""
        self.session = session

    def create(
        self,
        *,
        workflow_id: UUID,
        thread_id: str | None = None,
        user_id: UUID | None = None,
        actor_id: str = "system",
        correlation_id: UUID | None = None,
    ) -> WorkflowRunModel:
        """Create a new workflow run."""
        db_run = WorkflowRunModel(
            workflow_id=workflow_id,
            user_id=user_id,
            thread_id=thread_id or str(uuid4()),
            actor_id=actor_id,
            correlation_id=correlation_id,
        )
        self.session.add(db_run)
        self.session.commit()
        return db_run

    def get_by_id(self, run_id: UUID) -> WorkflowRunModel | None:
        """Get a workflow run by ID."""
        return self.session.query(WorkflowRunModel).filter(WorkflowRunModel.id == run_id).first()

    def get_by_workflow_id(self, workflow_id: UUID) -> list[WorkflowRunModel]:
        """Get every run of a workflow, so a restarted process can resume any of them."""
        return (
            self.session.query(WorkflowRunModel)
            .filter(WorkflowRunModel.workflow_id == workflow_id)
            .all()
        )


class CheckpointRepository:
    """Repository for the LangGraph durable checkpointer's storage.

    Checkpoints are keyed by `thread_id` / `checkpoint_ns` / `checkpoint_id`
    and cross-indexed by `workflow_id` so a run's latest state can be found
    without needing the checkpointer's own thread bookkeeping.
    """

    def __init__(self, session: Session):
        """Initialize with database session."""
        self.session = session

    def save(
        self,
        *,
        workflow_id: UUID,
        thread_id: str,
        checkpoint: dict[str, Any],
        workflow_run_id: UUID | None = None,
        checkpoint_ns: str = "",
        parent_checkpoint_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> CheckpointModel:
        """Persist a new checkpoint."""
        db_checkpoint = CheckpointModel(
            workflow_id=workflow_id,
            workflow_run_id=workflow_run_id,
            thread_id=thread_id,
            checkpoint_ns=checkpoint_ns,
            parent_checkpoint_id=parent_checkpoint_id,
            checkpoint=checkpoint,
            checkpoint_metadata=metadata or {},
        )
        self.session.add(db_checkpoint)
        self.session.commit()
        return db_checkpoint

    def get_latest_by_workflow_id(self, workflow_id: UUID) -> CheckpointModel | None:
        """Get the most recently written checkpoint for a workflow, if any."""
        return (
            self.session.query(CheckpointModel)
            .filter(CheckpointModel.workflow_id == workflow_id)
            .order_by(CheckpointModel.created_at.desc())
            .first()
        )


class JobPostingRepository:
    """Repository for discovered job postings.

    `create` lets the dedupe unique constraint on `dedupe_key` do the work:
    inserting a posting whose content already exists raises `IntegrityError`
    rather than silently creating a duplicate row.
    """

    def __init__(self, session: Session):
        """Initialize with database session."""
        self.session = session

    def create(
        self,
        *,
        source: str,
        title: str,
        company: str,
        description_hash: str,
        dedupe_key: str,
        normalized_json: dict[str, Any] | None = None,
        raw_json: dict[str, Any] | None = None,
        source_job_id: str | None = None,
        location: str | None = None,
        url: str | None = None,
        posted_at: datetime | None = None,
    ) -> JobPostingModel:
        """Insert a job posting. Raises `IntegrityError` on a duplicate `dedupe_key`."""
        db_posting = JobPostingModel(
            source=source,
            source_job_id=source_job_id,
            title=title,
            company=company,
            location=location,
            url=url,
            raw_json=raw_json or {},
            normalized_json=normalized_json or {},
            description_hash=description_hash,
            dedupe_key=dedupe_key,
            posted_at=posted_at,
        )
        self.session.add(db_posting)
        self.session.commit()
        return db_posting

    def get_by_id(self, job_posting_id: UUID) -> JobPostingModel | None:
        """Get a job posting by ID."""
        return (
            self.session.query(JobPostingModel).filter(JobPostingModel.id == job_posting_id).first()
        )

    def get_by_dedupe_key(self, dedupe_key: str) -> JobPostingModel | None:
        """Get the job posting already stored for this dedupe key, if any."""
        return (
            self.session.query(JobPostingModel)
            .filter(JobPostingModel.dedupe_key == dedupe_key)
            .first()
        )


class CandidateProfileRepository:
    """Repository for a user's versioned job-search targeting profile."""

    def __init__(self, session: Session):
        """Initialize with database session."""
        self.session = session

    def create(
        self,
        *,
        user_id: UUID,
        profile_version: int = 1,
        target_roles: list[str] | None = None,
        target_locations: list[str] | None = None,
        preferences: dict[str, Any] | None = None,
    ) -> CandidateProfileModel:
        """Insert a new profile version for a user."""
        db_profile = CandidateProfileModel(
            user_id=user_id,
            profile_version=profile_version,
            target_roles=target_roles or [],
            target_locations=target_locations or [],
            preferences=preferences or {},
        )
        self.session.add(db_profile)
        self.session.commit()
        return db_profile

    def get_latest_by_user_id(self, user_id: UUID) -> CandidateProfileModel | None:
        """Get a user's highest-numbered profile version, if any."""
        return (
            self.session.query(CandidateProfileModel)
            .filter(CandidateProfileModel.user_id == user_id)
            .order_by(CandidateProfileModel.profile_version.desc())
            .first()
        )

    def get_version(self, user_id: UUID, profile_version: int) -> CandidateProfileModel | None:
        """Get one numbered version of a user's profile, if it exists."""
        return (
            self.session.query(CandidateProfileModel)
            .filter(
                CandidateProfileModel.user_id == user_id,
                CandidateProfileModel.profile_version == profile_version,
            )
            .one_or_none()
        )

    def list_by_user_id(self, user_id: UUID) -> list[CandidateProfileModel]:
        """Every version of a user's profile, newest first."""
        return (
            self.session.query(CandidateProfileModel)
            .filter(CandidateProfileModel.user_id == user_id)
            .order_by(CandidateProfileModel.profile_version.desc())
            .all()
        )


class ApplicationRepository:
    """Repository for a user's tracked pursuit of a job posting.

    `status` is never written anywhere but `update_status`, and that method
    always runs the move through `validate_application_status_transition`
    first — the one path by which an application's lifecycle state can
    change, so a caller (including an LLM-driven one) can request a
    transition but never set the column outright.
    """

    def __init__(self, session: Session):
        """Initialize with database session."""
        self.session = session

    def create(
        self,
        *,
        job_posting_id: UUID,
        user_id: UUID,
        candidate_profile_id: UUID | None = None,
        resume_doc_id: str | None = None,
    ) -> ApplicationModel:
        """Start tracking a job posting for a user, in the initial DISCOVERED status."""
        db_application = ApplicationModel(
            job_posting_id=job_posting_id,
            user_id=user_id,
            candidate_profile_id=candidate_profile_id,
            resume_doc_id=resume_doc_id,
        )
        self.session.add(db_application)
        self.session.commit()
        return db_application

    def get_by_id(self, application_id: UUID) -> ApplicationModel | None:
        """Get an application by ID."""
        return (
            self.session.query(ApplicationModel)
            .filter(ApplicationModel.id == application_id)
            .first()
        )

    def update_status(
        self,
        application_id: UUID,
        new_status: ApplicationStatus,
        *,
        reason: str | None = None,
        actor: str = "system",
        now: datetime | None = None,
        quiet_since: datetime | None = None,
        commit: bool = True,
    ) -> ApplicationModel:
        """Move an application to `new_status`, and record that it moved.

        One transaction does three things, or none of them: the guarded
        `UPDATE` of `applications.status`, an `application.status_changed` row
        appended to `event_log`, and `application_status_view` moved to point
        at that row. There is no way to change the status that skips the event.

        Raises `ValueError` if the application does not exist,
        `InvalidApplicationTransition` if `new_status` is not reachable from
        the application's current status (e.g. DISCOVERED -> OFFER), or
        `ApplicationTransitionConflict` if another writer moved the
        application after it was read here.

        The write is `UPDATE ... WHERE id = ? AND status = <the status just
        validated against>`, for the reason `PendingCheckpointStore.close` is:
        of two writers racing from the same status exactly one updates a row,
        and only that one emits an event. `quiet_since` tightens the guard to
        `last_activity_at <= quiet_since`, which is how the stall check
        refuses to stall an application that became active after it was
        selected.

        `commit=False` leaves the change pending on the session so a caller
        can write an `outbox_events` row (see `OutboxEventRepository.create`)
        in the same transaction and commit both together.
        """
        db_application = self.get_by_id(application_id)
        if not db_application:
            raise ValueError(f"Application {application_id} not found")

        current = ApplicationStatus(db_application.status)
        held_from = (
            ApplicationStatus(db_application.resume_status)
            if db_application.resume_status
            else None
        )
        validate_application_status_transition(current, new_status, resume_status=held_from)
        next_held_from = resume_status_after(current, new_status, resume_status=held_from)

        now = now or datetime.utcnow()
        values: dict[Any, Any] = {
            ApplicationModel.status: new_status.value,
            ApplicationModel.resume_status: next_held_from.value if next_held_from else None,
            ApplicationModel.updated_at: now,
        }
        # Stalling is the absence of activity, not an instance of it.
        if new_status is not ApplicationStatus.STALLED:
            values[ApplicationModel.last_activity_at] = now
        # Only the first arrival: resuming a held application back to APPLIED
        # must not re-date when it was applied to.
        if new_status is ApplicationStatus.APPLIED and db_application.applied_at is None:
            values[ApplicationModel.applied_at] = now

        guard = [ApplicationModel.id == application_id, ApplicationModel.status == current.value]
        if quiet_since is not None:
            guard.append(ApplicationModel.last_activity_at <= quiet_since)
        updated = (
            self.session.query(ApplicationModel)
            .filter(*guard)
            .update(values, synchronize_session=False)
        )
        if updated != 1:
            raise ApplicationTransitionConflict(
                f"application {application_id} changed while moving it from "
                f"'{current.value}' to '{new_status.value}'"
            )
        self.session.refresh(db_application)

        event = EventLogRepository(self.session).append(
            aggregate_type=APPLICATION_AGGREGATE_TYPE,
            aggregate_id=application_id,
            event_type=APPLICATION_STATUS_CHANGED_EVENT,
            payload={
                "from": current.value,
                "to": new_status.value,
                "resume_status": next_held_from.value if next_held_from else None,
                "actor": actor,
                "reason": reason,
            },
            occurred_at=now,
            commit=False,
        )
        ApplicationStatusViewRepository(self.session).recompute(
            application_id=application_id,
            status=new_status.value,
            last_event_id=event.id,
            commit=False,
        )
        # The recommendation ledger's outcome, if this move is one (submitted,
        # a response, an interview, ...), committed with the move or not at all.
        stage_status_outcome(
            self.session,
            application_id=application_id,
            user_id=db_application.user_id,
            job_posting_id=db_application.job_posting_id,
            status=new_status,
            source_ref=f"event_log:{event.id}",
            occurred_at=now,
        )
        if commit:
            self.session.commit()
        return db_application


class ArtifactVersionRepository:
    """Repository for tailored resume/cover-letter drafts generated for an application.

    `create` runs `evidence` through `validate_evidence_links` before
    constructing the row, so a draft can never be persisted without citing
    the resume section(s) or project(s) it was generated from.
    """

    def __init__(self, session: Session):
        """Initialize with database session."""
        self.session = session

    def create(
        self,
        *,
        application_id: UUID,
        artifact_type: str,
        evidence: list[dict[str, Any]],
        version: int = 1,
        doc_id: str | None = None,
        content: str | None = None,
        generated_by: str | None = None,
    ) -> ArtifactVersionModel:
        """Insert a new artifact version. Raises `InvalidEvidenceLinkage` if `evidence` is empty."""
        validate_evidence_links(evidence)
        db_artifact = ArtifactVersionModel(
            application_id=application_id,
            artifact_type=artifact_type,
            version=version,
            doc_id=doc_id,
            content=content,
            evidence=evidence,
            generated_by=generated_by,
        )
        self.session.add(db_artifact)
        self.session.commit()
        return db_artifact

    def get_by_application_id(self, application_id: UUID) -> list[ArtifactVersionModel]:
        """Get every artifact version generated for an application."""
        return (
            self.session.query(ArtifactVersionModel)
            .filter(ArtifactVersionModel.application_id == application_id)
            .all()
        )


class CommunicationEventRepository:
    """Repository for recruiter-side signals tied to an application.

    `create` lets the unique constraints do the work: ingesting the same
    message twice -- the same `dedupe_key`, or the same `provider_message_id`
    for one application -- raises `IntegrityError` rather than creating a
    duplicate row.
    """

    def __init__(self, session: Session):
        """Initialize with database session."""
        self.session = session

    def create(
        self,
        *,
        application_id: UUID,
        classification: str,
        occurred_at: datetime,
        provider_message_id: str | None = None,
        metadata_json: dict[str, Any] | None = None,
        dedupe_key: str | None = None,
        commit: bool = True,
    ) -> CommunicationEventModel:
        """Insert a communication event. Raises `IntegrityError` on a duplicate message.

        `commit=False` flushes instead, so the row can be committed together
        with the transition and the outbox rows it caused.
        """
        db_event = CommunicationEventModel(
            application_id=application_id,
            classification=classification,
            provider_message_id=provider_message_id,
            dedupe_key=dedupe_key,
            occurred_at=occurred_at,
            metadata_json=metadata_json or {},
        )
        self.session.add(db_event)
        if commit:
            self.session.commit()
        else:
            self.session.flush()
        return db_event

    def get_by_dedupe_key(self, dedupe_key: str) -> CommunicationEventModel | None:
        """Get the row already recorded for this message, if any."""
        return (
            self.session.query(CommunicationEventModel)
            .filter(CommunicationEventModel.dedupe_key == dedupe_key)
            .first()
        )

    def get_by_application_id(self, application_id: UUID) -> list[CommunicationEventModel]:
        """Get every communication event recorded for an application."""
        return (
            self.session.query(CommunicationEventModel)
            .filter(CommunicationEventModel.application_id == application_id)
            .all()
        )


class ToolExecutionRepository:
    """Repository for the tool-execution ledger.

    Backs idempotency at the tool-call level: `claim` lets the unique
    constraint on `idempotency_key` decide who owns execution, mirroring
    `OperationRepository` but scoped to a specific tool and workflow run, with
    `receipt_json` as the value a retried call replays.
    """

    def __init__(self, session: Session):
        """Initialize with database session."""
        self.session = session

    def claim(
        self,
        idempotency_key: str,
        tool_name: str,
        workflow_id: UUID | None = None,
        *,
        request_fingerprint: str | None = None,
        policy_decision_id: UUID | None = None,
        approval_ref: str | None = None,
        approved_by: str | None = None,
    ) -> tuple[ToolExecutionModel, bool]:
        """Claim an idempotency key for a tool call.

        Returns (record, claimed). When `claimed` is True the caller owns the
        execution and must call `complete` or `fail`. When False, a record for
        this key already exists -- if completed, its `receipt_json` should be
        replayed instead of running the tool again.

        The keyword arguments record what authorized the call. They are
        written only by the attempt that wins the claim: an existing row keeps
        the decision it was originally executed under.
        """
        existing = self._row_for_key(idempotency_key)
        if existing is not None:
            return existing, False

        db_execution = ToolExecutionModel(
            workflow_id=workflow_id,
            tool_name=tool_name,
            idempotency_key=idempotency_key,
            status=ToolExecutionStatus.IN_PROGRESS.value,
            request_fingerprint=request_fingerprint,
            policy_decision_id=policy_decision_id,
            approval_ref=redact_text(approval_ref) if approval_ref else approval_ref,
            approved_by=redact_text(approved_by) if approved_by else approved_by,
        )
        self.session.add(db_execution)
        try:
            self.session.commit()
        except IntegrityError:
            # Lost the insert race: another attempt claimed this key first.
            self.session.rollback()
            winner = self._row_for_key(idempotency_key)
            if winner is None:  # pragma: no cover - unique violation implies a row
                raise
            return winner, False
        return db_execution, True

    def complete(
        self, idempotency_key: str, receipt: dict[str, Any], *, commit: bool = True
    ) -> ToolExecutionModel:
        """Record a successful outcome so a retried call replays `receipt`.

        `commit=False` stages the change so the caller can commit it together
        with the audit row and outbox event describing the same outcome.
        """
        db_execution = self._require_row(idempotency_key)
        now = datetime.utcnow()
        db_execution.status = ToolExecutionStatus.COMPLETED.value
        db_execution.receipt_json = redact(receipt)
        db_execution.error = None
        db_execution.updated_at = now
        db_execution.completed_at = now
        self._finish(commit)
        return db_execution

    def fail(self, idempotency_key: str, error: str, *, commit: bool = True) -> ToolExecutionModel:
        """Record a failed outcome."""
        db_execution = self._require_row(idempotency_key)
        db_execution.status = ToolExecutionStatus.FAILED.value
        db_execution.error = redact_text(error) if error else error
        db_execution.updated_at = datetime.utcnow()
        self._finish(commit)
        return db_execution

    def mark_unknown(self, idempotency_key: str) -> bool:
        """Flag an execution with no recorded outcome as in doubt.

        True when the row is now `unknown` (including when it already was).
        A completed row is never touched: its outcome is known.
        """
        self.session.query(ToolExecutionModel).filter(
            ToolExecutionModel.idempotency_key == idempotency_key,
            ToolExecutionModel.status.in_(
                [ToolExecutionStatus.IN_PROGRESS.value, ToolExecutionStatus.FAILED.value]
            ),
        ).update(
            {
                ToolExecutionModel.status: ToolExecutionStatus.UNKNOWN.value,
                ToolExecutionModel.updated_at: datetime.utcnow(),
            },
            synchronize_session=False,
        )
        self.session.commit()
        row = self._row_for_key(idempotency_key)
        return row is not None and row.status == ToolExecutionStatus.UNKNOWN.value

    def reclaim(
        self,
        idempotency_key: str,
        *,
        policy_decision_id: UUID | None = None,
        approval_ref: str | None = None,
        approved_by: str | None = None,
    ) -> bool:
        """Take an `unknown` execution back for another attempt.

        Only for a row the provider has confirmed never took effect. The
        update is conditional on the row still being `unknown`, so of two
        callers that both reconciled it, one re-executes and the other does
        not. The authorizing decision is replaced with the one this attempt
        runs under, since that is the decision the new call is made on.
        """
        updated = (
            self.session.query(ToolExecutionModel)
            .filter(
                ToolExecutionModel.idempotency_key == idempotency_key,
                ToolExecutionModel.status == ToolExecutionStatus.UNKNOWN.value,
            )
            .update(
                {
                    ToolExecutionModel.status: ToolExecutionStatus.IN_PROGRESS.value,
                    ToolExecutionModel.attempts: ToolExecutionModel.attempts + 1,
                    ToolExecutionModel.error: None,
                    ToolExecutionModel.policy_decision_id: policy_decision_id,
                    ToolExecutionModel.approval_ref: (
                        redact_text(approval_ref) if approval_ref else approval_ref
                    ),
                    ToolExecutionModel.approved_by: (
                        redact_text(approved_by) if approved_by else approved_by
                    ),
                    ToolExecutionModel.updated_at: datetime.utcnow(),
                },
                synchronize_session=False,
            )
        )
        self.session.commit()
        return updated == 1

    def get_by_key(self, idempotency_key: str) -> ToolExecutionModel | None:
        """Get the tool execution recorded under an idempotency key, if any."""
        return self._row_for_key(idempotency_key)

    def _finish(self, commit: bool) -> None:
        if commit:
            self.session.commit()
        else:
            self.session.flush()

    def _row_for_key(self, idempotency_key: str) -> ToolExecutionModel | None:
        return (
            self.session.query(ToolExecutionModel)
            .filter(ToolExecutionModel.idempotency_key == idempotency_key)
            .first()
        )

    def _require_row(self, idempotency_key: str) -> ToolExecutionModel:
        db_execution = self._row_for_key(idempotency_key)
        if not db_execution:
            raise ValueError(f"Tool execution '{idempotency_key}' not found")
        return db_execution


class PolicyDecisionRepository:
    """Repository for recorded policy verdicts.

    Every decision the policy engine reaches is written here for audit,
    independent of whether the underlying tool call ever ran.
    """

    def __init__(self, session: Session):
        """Initialize with database session."""
        self.session = session

    def create(
        self,
        *,
        principal: str,
        tool: str,
        args_hash: str,
        decision: str,
        workflow_id: UUID | None = None,
        requested_scopes: list[str] | None = None,
    ) -> PolicyDecisionModel:
        """Insert a policy decision record."""
        db_decision = PolicyDecisionModel(
            principal=principal,
            workflow_id=workflow_id,
            tool=tool,
            args_hash=args_hash,
            decision=decision,
            requested_scopes=requested_scopes or [],
        )
        self.session.add(db_decision)
        self.session.commit()
        return db_decision

    def get_by_id(self, decision_id: UUID) -> PolicyDecisionModel | None:
        """Get one recorded policy decision, if it exists."""
        return (
            self.session.query(PolicyDecisionModel)
            .filter(PolicyDecisionModel.id == decision_id)
            .first()
        )

    def get_by_workflow_id(self, workflow_id: UUID) -> list[PolicyDecisionModel]:
        """Get every policy decision recorded for a workflow run."""
        return (
            self.session.query(PolicyDecisionModel)
            .filter(PolicyDecisionModel.workflow_id == workflow_id)
            .all()
        )


class AuditEventRepository:
    """Repository for the append-only audit trail.

    Only `create` and reads are exposed here -- there is no `update` or
    `delete`, so application code has no path to rewrite or remove an event
    once it has been recorded.
    """

    def __init__(self, session: Session):
        """Initialize with database session."""
        self.session = session

    def create(
        self,
        *,
        actor: str,
        action: str,
        target_ref: str,
        result: str,
        workflow_id: UUID | None = None,
        policy_decision: str | None = None,
        policy_decision_id: UUID | None = None,
        operation_id: UUID | None = None,
        approval_ref: str | None = None,
        commit: bool = True,
    ) -> AuditEventModel:
        """Append an audit event.

        The free-text fields are redacted first. The trail is append-only, so
        a credential written here could never be taken back out.

        `commit=False` stages the row so it lands in the same transaction as
        the outcome it describes.
        """
        db_event = AuditEventModel(
            actor=redact_text(actor),
            workflow_id=workflow_id,
            action=redact_text(action),
            target_ref=redact_text(target_ref),
            policy_decision=policy_decision,
            policy_decision_id=policy_decision_id,
            operation_id=operation_id,
            approval_ref=redact_text(approval_ref) if approval_ref else approval_ref,
            result=result,
        )
        self.session.add(db_event)
        if commit:
            self.session.commit()
        else:
            self.session.flush()
        return db_event

    def get_by_operation_id(self, operation_id: UUID) -> list[AuditEventModel]:
        """Get every audit event recorded for one tool execution, oldest first."""
        return (
            self.session.query(AuditEventModel)
            .filter(AuditEventModel.operation_id == operation_id)
            .order_by(AuditEventModel.timestamp)
            .all()
        )

    def get_by_workflow_id(self, workflow_id: UUID) -> list[AuditEventModel]:
        """Get every audit event recorded for a workflow run, oldest first."""
        return (
            self.session.query(AuditEventModel)
            .filter(AuditEventModel.workflow_id == workflow_id)
            .order_by(AuditEventModel.timestamp)
            .all()
        )


class CredentialRepository:
    """Repository for credential *references*.

    A row here says that a credential exists, whose it is and what it may be
    used for. It cannot say what the credential is: `create` takes a
    `CredentialRef`, not a string, and the table has no column a token could
    be put in. The secret is in the OS secret store, filed under the reference
    (see `personalos.secrets.store`).
    """

    def __init__(self, session: Session):
        """Initialize with database session."""
        self.session = session

    def create(
        self,
        *,
        ref: CredentialRef,
        kind: CredentialKind,
        user_id: UUID | None = None,
        scopes: list[str] | None = None,
    ) -> CredentialModel:
        """Record that a credential exists. Raises `IntegrityError` on a duplicate ref."""
        if not isinstance(ref, CredentialRef):
            # Not coerced from a string on purpose: a caller holding a raw
            # token and a caller holding a reference look identical as `str`.
            raise TypeError("CredentialRepository.create requires a CredentialRef")
        db_credential = CredentialModel(
            user_id=user_id,
            provider=ref.provider,
            kind=CredentialKind(kind).value,
            credential_ref=str(ref),
            scopes=list(scopes or []),
        )
        self.session.add(db_credential)
        self.session.commit()
        return db_credential

    def record_connected(
        self,
        *,
        ref: CredentialRef,
        kind: CredentialKind,
        scopes: list[str],
        user_id: UUID | None = None,
        consent_expires_at: datetime | None = None,
    ) -> CredentialModel:
        """Record a fresh consent: create the row, or reactivate and update it.

        A reconnect after a revoke reuses the row, so a reference keeps one
        history. The secret itself is the caller's to write to the store.
        """
        if not isinstance(ref, CredentialRef):
            raise TypeError("CredentialRepository.record_connected requires a CredentialRef")
        db_credential = self.get_by_ref(ref)
        if db_credential is None:
            db_credential = CredentialModel(
                user_id=user_id,
                provider=ref.provider,
                credential_ref=str(ref),
            )
            self.session.add(db_credential)
        now = datetime.utcnow()
        db_credential.kind = CredentialKind(kind).value
        db_credential.scopes = list(scopes)
        db_credential.status = "active"
        db_credential.consent_expires_at = consent_expires_at
        db_credential.updated_at = now
        self.session.commit()
        return db_credential

    def list_by_provider(
        self,
        provider: str,
        *,
        access: Access,
        include_unowned: bool = False,
        active_only: bool = True,
    ) -> list[CredentialModel]:
        """Every credential recorded for a provider that `access` may see, newest change first.

        A scoped `access` sees the references its owner connected, plus -- with
        `include_unowned`, which the API passes only for an `admin` token --
        the install-wide ones nobody owns. `SYSTEM_ACCESS` sees every one.
        """
        query = self.session.query(CredentialModel).filter(CredentialModel.provider == provider)
        owner = owner_of(access)
        if owner is not None:
            owned = CredentialModel.user_id == owner
            query = query.filter(
                or_(owned, CredentialModel.user_id.is_(None)) if include_unowned else owned
            )
        if active_only:
            query = query.filter(CredentialModel.status == "active")
        return query.order_by(
            CredentialModel.updated_at.desc(), CredentialModel.credential_ref
        ).all()

    def get_by_ref(self, ref: CredentialRef) -> CredentialModel | None:
        """Get the row for a reference, if one was recorded."""
        return (
            self.session.query(CredentialModel)
            .filter(CredentialModel.credential_ref == str(ref))
            .first()
        )

    def list_for_user(
        self, user_id: UUID, *, provider: str | None = None, active_only: bool = True
    ) -> list[CredentialModel]:
        """Every credential a user has connected, oldest first."""
        query = self.session.query(CredentialModel).filter(CredentialModel.user_id == user_id)
        if provider is not None:
            query = query.filter(CredentialModel.provider == provider)
        if active_only:
            query = query.filter(CredentialModel.status == "active")
        return query.order_by(CredentialModel.created_at, CredentialModel.credential_ref).all()

    def mark_exchanged(self, ref: CredentialRef) -> CredentialModel:
        """Record that a credential was just exchanged for an access token."""
        db_credential = self._require_row(ref)
        now = datetime.utcnow()
        db_credential.last_exchanged_at = now
        db_credential.updated_at = now
        self.session.commit()
        return db_credential

    def revoke(self, ref: CredentialRef) -> CredentialModel:
        """Mark a credential unusable. The caller deletes the secret itself."""
        db_credential = self._require_row(ref)
        db_credential.status = "revoked"
        db_credential.updated_at = datetime.utcnow()
        self.session.commit()
        return db_credential

    def _require_row(self, ref: CredentialRef) -> CredentialModel:
        db_credential = self.get_by_ref(ref)
        if not db_credential:
            raise ValueError(f"Credential '{ref}' not found")
        return db_credential


#: How many times one `OutboxEventRepository.claim_next` call moves on to the
#: next row after another worker claimed the one it read.
_CLAIM_RACE_RETRIES = 8


class OutboxEventRepository:
    """Repository for the transactional outbox.

    `create(..., commit=False)` lets a caller stage an outbox row alongside a
    domain mutation (e.g. `ApplicationRepository.update_status(...,
    commit=False)`) and commit both in one transaction, so the outbound
    message can never be lost relative to the change that produced it.

    `claim_next` is the exactly-once claim a dispatch worker uses: on
    Postgres it takes the row with `SELECT ... FOR UPDATE SKIP LOCKED` so
    concurrent workers never block on or double-claim the same row; on any
    other dialect (SQLite in tests) it falls back to an atomic conditional
    UPDATE keyed on the row still being in the state it was read in, which
    gives the same exactly-once guarantee for a single-writer database.

    A claim is a lease when the caller asks for one (`reclaim_after`): a row
    left IN_PROGRESS longer than that by a worker that crashed before settling
    it is claimable again. Without `reclaim_after` an IN_PROGRESS row is never
    handed out twice, which is what the workflow-command queue relies on: its
    commands run for as long as they run, under a lease of their own.
    """

    def __init__(self, session: Session):
        """Initialize with database session."""
        self.session = session

    def create(
        self,
        *,
        type: str,
        payload: dict[str, Any],
        dedupe_key: str | None = None,
        commit: bool = True,
        id: UUID | None = None,
    ) -> OutboxEventModel:
        """Stage an outbox row. Raises `IntegrityError` on a duplicate `dedupe_key`.

        `id`, when given, is the row's primary key -- an enveloped event is
        stored under its own `event_id`, so a log line naming either names both.
        """
        db_event = OutboxEventModel(
            type=type,
            payload_json=redact(payload),
            dedupe_key=dedupe_key,
            status=OutboxEventStatus.PENDING.value,
        )
        if id is not None:
            db_event.id = id
        self.session.add(db_event)
        if commit:
            self.session.commit()
        else:
            self.session.flush()
        return db_event

    def claim_next(
        self,
        type: str | None = None,
        *,
        exclude_types: Sequence[str] = (),
        reclaim_after: timedelta | None = None,
        now: datetime | None = None,
    ) -> OutboxEventModel | None:
        """Claim the oldest claimable outbox row for dispatch, or None if none is claimable.

        `type`, when given, narrows the claim to rows of that type, so a
        consumer that handles one kind of message cannot claim -- and then
        strand -- a row meant for another. `exclude_types` is the converse,
        for a general dispatcher sharing the table with a dedicated consumer.

        `reclaim_after` makes IN_PROGRESS rows whose claim is older than that
        claimable too (see the class docstring). A PENDING row whose
        `available_at` is still in the future is backing off after a failed
        delivery and is not claimable yet. Each claim stamps `claimed_at` and
        increments `attempts`.

        The caller owns the returned row's dispatch and must follow up with
        `mark_dispatched` or `mark_failed`.
        """
        now = now or datetime.utcnow()
        claimable = and_(
            OutboxEventModel.status == OutboxEventStatus.PENDING.value,
            or_(OutboxEventModel.available_at.is_(None), OutboxEventModel.available_at <= now),
        )
        if reclaim_after is not None:
            claimable = or_(
                claimable,
                and_(
                    OutboxEventModel.status == OutboxEventStatus.IN_PROGRESS.value,
                    or_(
                        OutboxEventModel.claimed_at.is_(None),
                        OutboxEventModel.claimed_at <= now - reclaim_after,
                    ),
                ),
            )
        query = self.session.query(OutboxEventModel).filter(claimable)
        if type is not None:
            query = query.filter(OutboxEventModel.type == type)
        if exclude_types:
            query = query.filter(OutboxEventModel.type.notin_(list(exclude_types)))
        query = query.order_by(OutboxEventModel.created_at, OutboxEventModel.id)
        if self.session.bind is not None and self.session.bind.dialect.name == "postgresql":
            query = query.with_for_update(skip_locked=True)

        # A lost race means another worker took *that* row, not that nothing is
        # left, so look again -- a bounded number of times, to stay a single
        # poll under contention rather than a spin.
        for _ in range(_CLAIM_RACE_RETRIES + 1):
            candidate = query.first()
            if candidate is None:
                # End the read transaction, so a long-polling worker holds no
                # snapshot open between polls.
                self.session.commit()
                return None

            # Compare-and-set on the state just read: under SKIP LOCKED it can
            # only succeed, and without it (SQLite) it is what excludes a
            # second claimer that read the same row before this one's write
            # landed.
            same_claim = (
                OutboxEventModel.claimed_at.is_(None)
                if candidate.claimed_at is None
                else OutboxEventModel.claimed_at == candidate.claimed_at
            )
            updated = (
                self.session.query(OutboxEventModel)
                .filter(
                    OutboxEventModel.id == candidate.id,
                    OutboxEventModel.status == candidate.status,
                    same_claim,
                )
                .update(
                    {
                        OutboxEventModel.status: OutboxEventStatus.IN_PROGRESS.value,
                        OutboxEventModel.claimed_at: now,
                        OutboxEventModel.attempts: OutboxEventModel.attempts + 1,
                    },
                    synchronize_session=False,
                )
            )
            self.session.commit()
            if updated == 1:
                self.session.refresh(candidate)
                return candidate
        # Lost every race this poll; the caller polls again.
        return None

    def mark_dispatched(self, outbox_event_id: UUID) -> OutboxEventModel:
        """Record that a claimed row was successfully dispatched."""
        db_event = self._require_row(outbox_event_id)
        db_event.status = OutboxEventStatus.DISPATCHED.value
        db_event.dispatched_at = datetime.utcnow()
        self.session.commit()
        return db_event

    def mark_failed(self, outbox_event_id: UUID) -> OutboxEventModel:
        """Record that dispatch failed, leaving the row for inspection (not retried)."""
        db_event = self._require_row(outbox_event_id)
        db_event.status = OutboxEventStatus.FAILED.value
        self.session.commit()
        return db_event

    def get_by_dedupe_key(self, dedupe_key: str) -> OutboxEventModel | None:
        """Get the outbox row already staged for this dedupe key, if any."""
        return (
            self.session.query(OutboxEventModel)
            .filter(OutboxEventModel.dedupe_key == dedupe_key)
            .first()
        )

    def _require_row(self, outbox_event_id: UUID) -> OutboxEventModel:
        db_event = (
            self.session.query(OutboxEventModel)
            .filter(OutboxEventModel.id == outbox_event_id)
            .first()
        )
        if not db_event:
            raise ValueError(f"Outbox event {outbox_event_id} not found")
        return db_event


class EventLogRepository:
    """Repository for the immutable, append-only domain event history.

    Only `append` and reads are exposed here -- there is no `update` or
    `delete`, matching `AuditEventRepository`'s contract: the only way to
    change this log is to add to it. Projections (e.g.
    `application_status_view`) are rebuilt from these rows rather than the
    rows themselves ever changing.
    """

    def __init__(self, session: Session):
        """Initialize with database session."""
        self.session = session

    def append(
        self,
        *,
        aggregate_type: str,
        aggregate_id: UUID,
        event_type: str,
        payload: dict[str, Any],
        occurred_at: datetime | None = None,
        commit: bool = True,
    ) -> EventLogModel:
        """Append an event. `commit=False` to write it in the same transaction as other changes."""
        db_event = EventLogModel(
            aggregate_type=aggregate_type,
            aggregate_id=aggregate_id,
            event_type=event_type,
            payload_json=redact(payload),
            occurred_at=occurred_at or datetime.utcnow(),
        )
        self.session.add(db_event)
        if commit:
            self.session.commit()
        else:
            self.session.flush()
        return db_event

    def get_by_aggregate_id(self, aggregate_id: UUID) -> list[EventLogModel]:
        """Get every event recorded for an aggregate, oldest first."""
        return (
            self.session.query(EventLogModel)
            .filter(EventLogModel.aggregate_id == aggregate_id)
            .order_by(EventLogModel.occurred_at, EventLogModel.id)
            .all()
        )


class ApplicationStatusViewRepository:
    """Repository for the mutable current-status projection of an application.

    `recompute` is the only write path -- it overwrites the single row for an
    `application_id` rather than accumulating history, since history lives in
    `event_log`, not here.
    """

    def __init__(self, session: Session):
        """Initialize with database session."""
        self.session = session

    def recompute(
        self,
        *,
        application_id: UUID,
        status: str,
        last_event_id: UUID | None = None,
        commit: bool = True,
    ) -> ApplicationStatusViewModel:
        """Overwrite the projection for `application_id` with its recomputed state."""
        db_view = self.get_by_application_id(application_id)
        now = datetime.utcnow()
        if db_view is None:
            db_view = ApplicationStatusViewModel(
                application_id=application_id,
                status=status,
                last_event_id=last_event_id,
                updated_at=now,
            )
            self.session.add(db_view)
        else:
            db_view.status = status
            db_view.last_event_id = last_event_id
            db_view.updated_at = now
        if commit:
            self.session.commit()
        else:
            self.session.flush()
        return db_view

    def get_by_application_id(self, application_id: UUID) -> ApplicationStatusViewModel | None:
        """Get the current-status projection for an application, if computed."""
        return (
            self.session.query(ApplicationStatusViewModel)
            .filter(ApplicationStatusViewModel.application_id == application_id)
            .first()
        )


# --- Semantic retrieval (pgvector) -------------------------------------------
#
# `find_similar` on each repository below branches on dialect exactly like
# `OutboxEventRepository.claim_next` does for its claim query: on Postgres it
# pushes ranking into the database via pgvector's `cosine_distance` operator
# (backed by the ivfflat index from the migration); on any other dialect
# (SQLite in tests) it pulls the candidate rows and ranks them in Python with
# `_cosine_similarity`. Both paths return the same shape -- a list of
# `(row, similarity)` pairs, above `min_similarity`, most similar first --
# so callers don't need to know which path ran.


class EvidenceChunkRepository:
    """Repository for resume/project evidence chunks used in evidence-grounded job matching."""

    def __init__(self, session: Session):
        """Initialize with database session."""
        self.session = session

    def create(
        self,
        *,
        user_id: UUID,
        source_type: str,
        chunk_text: str,
        embedding: list[float],
        embedding_model: str,
        source_ref: str | None = None,
        chunk_index: int = 0,
        embedding_version: str = "1",
        commit: bool = True,
    ) -> EvidenceChunkModel:
        """Embed and store one chunk of a candidate's resume or project write-up."""
        db_chunk = EvidenceChunkModel(
            user_id=user_id,
            source_type=source_type,
            source_ref=source_ref,
            # Redacted before it reaches the vector store: retrieved chunks are
            # pasted into model context verbatim.
            chunk_text=redact_text(chunk_text),
            chunk_index=chunk_index,
            embedding=embedding,
            embedding_model=embedding_model,
            embedding_version=embedding_version,
        )
        self.session.add(db_chunk)
        if commit:
            self.session.commit()
        else:
            self.session.flush()
        return db_chunk

    def find_similar(
        self,
        *,
        query_embedding: list[float],
        embedding_model: str,
        user_id: UUID | None = None,
        top_k: int = 5,
        min_similarity: float = 0.0,
    ) -> list[tuple[EvidenceChunkModel, float]]:
        """Rank chunks for `embedding_model` by cosine similarity to `query_embedding`."""
        query = self.session.query(EvidenceChunkModel).filter(
            EvidenceChunkModel.embedding_model == embedding_model,
            # A retired chunk stays only so old citations resolve; it is not evidence.
            EvidenceChunkModel.retired_at.is_(None),
        )
        if user_id is not None:
            query = query.filter(EvidenceChunkModel.user_id == user_id)

        if self.session.bind is not None and self.session.bind.dialect.name == "postgresql":
            distance = EvidenceChunkModel.embedding.cosine_distance(query_embedding)
            rows = query.add_columns(distance).order_by(distance).limit(top_k).all()
            return [(chunk, 1 - dist) for chunk, dist in rows if (1 - dist) >= min_similarity]

        scored = [
            (chunk, _cosine_similarity(query_embedding, chunk.embedding)) for chunk in query.all()
        ]
        scored = [pair for pair in scored if pair[1] >= min_similarity]
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:top_k]


class JobPostingEmbeddingRepository:
    """Repository for job-posting-description embeddings, scoped per embedding model/version.

    A new `embedding_model` (or `embedding_version`) never overwrites an
    existing row for the same posting -- see `create`'s `IntegrityError` on a
    duplicate (posting, model, version) -- so re-embedding after a model
    change is an additive rollout rather than a destructive one.
    """

    def __init__(self, session: Session):
        """Initialize with database session."""
        self.session = session

    def create(
        self,
        *,
        job_posting_id: UUID,
        embedding: list[float],
        embedding_model: str,
        embedding_version: str = "1",
        commit: bool = True,
    ) -> JobPostingEmbeddingModel:
        """Store an embedding of a job posting's description. Raises `IntegrityError` on a duplicate."""
        db_embedding = JobPostingEmbeddingModel(
            job_posting_id=job_posting_id,
            embedding=embedding,
            embedding_model=embedding_model,
            embedding_version=embedding_version,
        )
        self.session.add(db_embedding)
        if commit:
            self.session.commit()
        else:
            self.session.flush()
        return db_embedding

    def find_similar(
        self,
        *,
        query_embedding: list[float],
        embedding_model: str,
        top_k: int = 5,
        min_similarity: float = 0.0,
    ) -> list[tuple[JobPostingEmbeddingModel, float]]:
        """Rank postings for `embedding_model` by cosine similarity to `query_embedding`.

        Used for both semantic scoring (rank postings against a candidate
        profile embedding) and near-duplicate detection (rank a new
        posting's embedding against existing ones and flag near-1.0 hits).
        """
        query = self.session.query(JobPostingEmbeddingModel).filter(
            JobPostingEmbeddingModel.embedding_model == embedding_model
        )

        if self.session.bind is not None and self.session.bind.dialect.name == "postgresql":
            distance = JobPostingEmbeddingModel.embedding.cosine_distance(query_embedding)
            rows = query.add_columns(distance).order_by(distance).limit(top_k).all()
            return [(posting, 1 - dist) for posting, dist in rows if (1 - dist) >= min_similarity]

        scored = [
            (posting, _cosine_similarity(query_embedding, posting.embedding))
            for posting in query.all()
        ]
        scored = [pair for pair in scored if pair[1] >= min_similarity]
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:top_k]


class MessageEmbeddingRepository:
    """Repository for recruiter-message embeddings, enabling semantic search over communications.

    Mirrors `JobPostingEmbeddingRepository`'s per-model versioning, scoped to
    `communication_events` instead of `job_postings`.
    """

    def __init__(self, session: Session):
        """Initialize with database session."""
        self.session = session

    def create(
        self,
        *,
        communication_event_id: UUID,
        embedding: list[float],
        embedding_model: str,
        embedding_version: str = "1",
        commit: bool = True,
    ) -> MessageEmbeddingModel:
        """Store an embedding of a recruiter communication's text. Raises `IntegrityError` on a duplicate."""
        db_embedding = MessageEmbeddingModel(
            communication_event_id=communication_event_id,
            embedding=embedding,
            embedding_model=embedding_model,
            embedding_version=embedding_version,
        )
        self.session.add(db_embedding)
        if commit:
            self.session.commit()
        else:
            self.session.flush()
        return db_embedding

    def find_similar(
        self,
        *,
        query_embedding: list[float],
        embedding_model: str,
        top_k: int = 5,
        min_similarity: float = 0.0,
    ) -> list[tuple[MessageEmbeddingModel, float]]:
        """Rank messages for `embedding_model` by cosine similarity to `query_embedding`."""
        query = self.session.query(MessageEmbeddingModel).filter(
            MessageEmbeddingModel.embedding_model == embedding_model
        )

        if self.session.bind is not None and self.session.bind.dialect.name == "postgresql":
            distance = MessageEmbeddingModel.embedding.cosine_distance(query_embedding)
            rows = query.add_columns(distance).order_by(distance).limit(top_k).all()
            return [(message, 1 - dist) for message, dist in rows if (1 - dist) >= min_similarity]

        scored = [
            (message, _cosine_similarity(query_embedding, message.embedding))
            for message in query.all()
        ]
        scored = [pair for pair in scored if pair[1] >= min_similarity]
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:top_k]
