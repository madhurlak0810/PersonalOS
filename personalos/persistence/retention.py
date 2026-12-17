"""Applies a `RetentionPolicy`: removes what has expired, once, and says what it removed.

One pass runs every `RetentionClass` in `RETENTION_ORDER`, each in its own
transaction, so a class that fails leaves the others' work committed and is
tried again on the next pass. Every rule selects rows by age *and* state, and
removes or rewrites them so they no longer match, which is what makes a pass
idempotent: a second pass over the same data finds nothing left to do.

What no rule touches (`personalos.domain.retention.PROTECTED_TABLES`): the
audit trail -- `audit_events`, `policy_decisions`, `approvals`,
`tool_executions`. What no rule removes: an application, its lifecycle events,
the newest version of any draft, a draft an action referenced, any draft of
an application that was submitted, a recruiter reply, evidence any
remaining artifact version cites, and a job posting any application points to.

Portable SQL through the ORM, with the few JSON checks done in Python, so the
same rules run on PostgreSQL and on the SQLite the unit tests use. The volumes
are one person's, so loading ids into memory is fine.
"""

import json
import logging
import re
from collections import defaultdict
from collections.abc import Callable, Iterable
from datetime import datetime
from typing import Any
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from personalos.domain.progress import WORKFLOW_AGGREGATE
from personalos.domain.retention import (
    EMAIL_CONTENT_KEYS,
    EMAIL_CONTENT_REMOVED_KEY,
    KEPT_CHECKPOINTS_PER_THREAD,
    PRUNABLE_ARTIFACT_TYPES,
    RETENTION_ORDER,
    RetentionClass,
    RetentionPolicy,
    RetentionReport,
)
from personalos.persistence.event_inbox import forget_consumed_events
from personalos.persistence.event_outbox import (
    remove_delivered_events,
    remove_parked_events,
    stored_payloads,
)
from personalos.persistence.models import (
    ApplicationModel,
    ApplicationStatusViewModel,
    ArtifactVersionModel,
    AuditEventModel,
    CheckpointModel,
    CheckpointWriteModel,
    CommunicationEventModel,
    EventLogModel,
    EvidenceChunkModel,
    JobPostingEmbeddingModel,
    JobPostingModel,
    MessageEmbeddingModel,
    PostingMatchModel,
    RecommendationDecisionModel,
    RecommendationModel,
    RecommendationOutcomeModel,
    ToolExecutionModel,
    WorkflowRunModel,
)
from personalos.persistence.recommendations import delete_recommendations

logger = logging.getLogger(__name__)

#: Rows per `DELETE ... WHERE id IN (...)`, well under every driver's limit.
DELETE_BATCH = 500

_UUID = re.compile(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}")

#: `workflow_runs.status` values a run with nothing left to do can have.
_ACTIVE_RUN_STATUSES = ("pending", "running")


def _utcnow() -> datetime:
    return datetime.utcnow()


def delete_ids(session: Session, model: Any, column: Any, ids: Iterable[Any]) -> int:
    """Delete the rows of `model` whose `column` is in `ids`, in batches. Returns the count."""
    ids = list(ids)
    removed = 0
    for start in range(0, len(ids), DELETE_BATCH):
        batch = ids[start : start + DELETE_BATCH]
        removed += session.query(model).filter(column.in_(batch)).delete(synchronize_session=False)
    return removed


class RetentionSweeper:
    """Runs one retention pass over a database. The worker schedules `sweep`."""

    def __init__(
        self,
        session_factory: Callable[[], Session],
        policy: RetentionPolicy | None = None,
        *,
        clock: Callable[[], datetime] = _utcnow,
    ):
        """Apply `policy` (the defaults if omitted), timing expiry by `clock` (naive UTC)."""
        self.session_factory = session_factory
        self.policy = policy or RetentionPolicy()
        self.clock = clock

    def sweep(self) -> RetentionReport:
        """Remove everything that has expired. The worker's scheduled entry point."""
        return self.run(dry_run=False)

    def run(self, *, dry_run: bool = False) -> RetentionReport:
        """One pass over every class. A dry run counts and changes nothing.

        A dry run counts each class against the data as it is, so evidence
        that only an expired draft cites is not counted until the draft is gone.
        """
        now = self.clock()
        report = RetentionReport(dry_run=dry_run)
        rules: dict[RetentionClass, Callable[[Session, datetime, datetime], dict[str, int]]] = {
            RetentionClass.PROCESSED_EVENTS: self._processed_events,
            RetentionClass.WORKFLOW_HISTORY: self._workflow_history,
            RetentionClass.FAILED_PAYLOADS: self._failed_payloads,
            RetentionClass.EMAIL_CONTENT: self._email_content,
            RetentionClass.DRAFTS: self._drafts,
            RetentionClass.RETIRED_EVIDENCE: self._retired_evidence,
            RetentionClass.CLOSED_POSTINGS: self._closed_postings,
            RetentionClass.RECOMMENDATIONS: self._recommendations,
        }
        for retention_class in RETENTION_ORDER:
            cutoff = self.policy.cutoff(retention_class, now)
            if cutoff is None:
                continue
            session = self.session_factory()
            try:
                counts = rules[retention_class](session, cutoff, now)
                if dry_run:
                    session.rollback()
                else:
                    session.commit()
            except Exception:
                session.rollback()
                raise
            finally:
                session.close()
            for table, count in counts.items():
                if count:
                    report.record(retention_class, table, count)
        summary = report.as_dict()
        logger.info(
            "retention %s %d row(s)",
            "would remove" if dry_run else "removed",
            report.total,
            extra={"retention": summary},
        )
        return report

    # ------------------------------------------------------------------
    # Rules. Each returns {table: rows removed (or rewritten)}.
    # ------------------------------------------------------------------

    def _processed_events(self, session: Session, cutoff: datetime, now: datetime) -> dict:
        outbox = remove_delivered_events(session, cutoff)
        session.flush()
        # A consumer's record of an event stays while the event can still be
        # handed out: as long as an outbox row with its dedupe key exists.
        return {
            "outbox_events": outbox,
            "consumed_events": forget_consumed_events(session, cutoff),
        }

    def _workflow_history(self, session: Session, cutoff: datetime, now: datetime) -> dict:
        active = select(WorkflowRunModel.workflow_id).where(
            WorkflowRunModel.status.in_(_ACTIVE_RUN_STATUSES)
        )
        pinned = select(ApplicationStatusViewModel.last_event_id).where(
            ApplicationStatusViewModel.last_event_id.isnot(None)
        )
        progress = [
            row_id
            for (row_id,) in session.query(EventLogModel.id).filter(
                EventLogModel.aggregate_type == WORKFLOW_AGGREGATE,
                EventLogModel.created_at < cutoff,
                ~EventLogModel.aggregate_id.in_(active),
                ~EventLogModel.id.in_(pinned),
            )
        ]
        counts = {"event_log": delete_ids(session, EventLogModel, EventLogModel.id, progress)}
        counts.update(self._compact_finished_threads(session, cutoff, ("completed",)))
        return counts

    def _failed_payloads(self, session: Session, cutoff: datetime, now: datetime) -> dict:
        counts = {"outbox_events": remove_parked_events(session, cutoff)}
        counts.update(self._compact_finished_threads(session, cutoff, ("failed", "cancelled")))
        return counts

    def _compact_finished_threads(
        self, session: Session, cutoff: datetime, statuses: tuple[str, ...]
    ) -> dict[str, int]:
        """Drop all but the newest checkpoints of runs that ended in `statuses` before `cutoff`.

        The newest checkpoint is what the status view, the failures view and a
        retry read, and its writes hold the error a failure shows; it and its
        parent stay, with their writes. Only the history behind them goes.
        """
        threads = [
            thread_id
            for (thread_id,) in session.query(WorkflowRunModel.thread_id).filter(
                WorkflowRunModel.status.in_(statuses),
                WorkflowRunModel.updated_at < cutoff,
            )
        ]
        checkpoints = writes = 0
        for thread_id in threads:
            by_namespace: dict[str, list[tuple[Any, str]]] = defaultdict(list)
            for row_id, namespace, checkpoint_id in session.query(
                CheckpointModel.id, CheckpointModel.checkpoint_ns, CheckpointModel.checkpoint_id
            ).filter(CheckpointModel.thread_id == thread_id):
                by_namespace[namespace].append((row_id, checkpoint_id))
            for namespace, rows in by_namespace.items():
                rows.sort(key=lambda row: row[1], reverse=True)
                expired = rows[KEPT_CHECKPOINTS_PER_THREAD:]
                if not expired:
                    continue
                expired_ids = [checkpoint_id for _, checkpoint_id in expired]
                for start in range(0, len(expired_ids), DELETE_BATCH):
                    writes += (
                        session.query(CheckpointWriteModel)
                        .filter(
                            CheckpointWriteModel.thread_id == thread_id,
                            CheckpointWriteModel.checkpoint_ns == namespace,
                            CheckpointWriteModel.checkpoint_id.in_(
                                expired_ids[start : start + DELETE_BATCH]
                            ),
                        )
                        .delete(synchronize_session=False)
                    )
                checkpoints += delete_ids(
                    session, CheckpointModel, CheckpointModel.id, [row_id for row_id, _ in expired]
                )
        return {"checkpoints": checkpoints, "checkpoint_writes": writes}

    def _email_content(self, session: Session, cutoff: datetime, now: datetime) -> dict:
        scrubbed = 0
        for row in session.query(CommunicationEventModel).filter(
            CommunicationEventModel.created_at < cutoff
        ):
            metadata = dict(row.metadata_json or {})
            if not any(metadata.get(key) is not None for key in EMAIL_CONTENT_KEYS):
                continue
            for key in EMAIL_CONTENT_KEYS:
                metadata.pop(key, None)
            metadata[EMAIL_CONTENT_REMOVED_KEY] = now.isoformat()
            row.metadata_json = metadata
            row.updated_at = now
            scrubbed += 1
        vectors = [
            row_id
            for (row_id,) in session.query(MessageEmbeddingModel.id).filter(
                MessageEmbeddingModel.created_at < cutoff
            )
        ]
        return {
            "communication_events": scrubbed,
            "message_embeddings": delete_ids(
                session, MessageEmbeddingModel, MessageEmbeddingModel.id, vectors
            ),
        }

    def _drafts(self, session: Session, cutoff: datetime, now: datetime) -> dict:
        versions = session.query(
            ArtifactVersionModel.id,
            ArtifactVersionModel.application_id,
            ArtifactVersionModel.artifact_type,
            ArtifactVersionModel.version,
            ArtifactVersionModel.created_at,
        ).all()
        newest: dict[tuple[UUID, str], int] = {}
        for _, application_id, artifact_type, version, _ in versions:
            key = (application_id, artifact_type)
            newest[key] = max(newest.get(key, version), version)
        submitted = {
            application_id
            for (application_id,) in session.query(ApplicationModel.id).filter(
                ApplicationModel.applied_at.isnot(None)
            )
        }
        referenced = referenced_ids(session)
        expired = [
            version_id
            for version_id, application_id, artifact_type, version, created_at in versions
            if artifact_type in PRUNABLE_ARTIFACT_TYPES
            and created_at < cutoff
            and version < newest[(application_id, artifact_type)]
            and application_id not in submitted
            and str(version_id).lower() not in referenced
        ]
        return {
            "artifact_versions": delete_ids(
                session, ArtifactVersionModel, ArtifactVersionModel.id, expired
            )
        }

    def _retired_evidence(self, session: Session, cutoff: datetime, now: datetime) -> dict:
        cited = cited_evidence_ids(session)
        expired = [
            chunk_id
            for (chunk_id,) in session.query(EvidenceChunkModel.id).filter(
                EvidenceChunkModel.retired_at.isnot(None),
                EvidenceChunkModel.retired_at < cutoff,
            )
            if str(chunk_id).lower() not in cited
        ]
        return {
            "evidence_chunks": delete_ids(
                session, EvidenceChunkModel, EvidenceChunkModel.id, expired
            )
        }

    def _closed_postings(self, session: Session, cutoff: datetime, now: datetime) -> dict:
        """Postings closed before `cutoff` that no application references, with their vectors and matches.

        The reference check is in the query itself, so an application created
        against a posting while this pass runs keeps it: the row is no longer
        selected, or (on the delete racing an insert) the foreign key refuses
        the delete and the pass is retried.
        """
        referenced = select(ApplicationModel.job_posting_id)
        expired = [
            posting_id
            for (posting_id,) in session.query(JobPostingModel.id).filter(
                JobPostingModel.closed_at.isnot(None),
                JobPostingModel.closed_at < cutoff,
                ~JobPostingModel.id.in_(referenced),
            )
        ]
        vectors = delete_ids(
            session, JobPostingEmbeddingModel, JobPostingEmbeddingModel.job_posting_id, expired
        )
        matches = delete_ids(session, PostingMatchModel, PostingMatchModel.job_posting_id, expired)
        return {
            "job_posting_embeddings": vectors,
            "posting_matches": matches,
            "job_postings": delete_ids(session, JobPostingModel, JobPostingModel.id, expired),
        }

    def _recommendations(self, session: Session, cutoff: datetime, now: datetime) -> dict:
        """Ledger chains whose every row, decision and outcome is older than `cutoff`.

        A chain goes whole -- the latest row, the rows it corrects, and every
        decision and outcome recorded against any of them -- so the report
        never sees a recommendation without its history, or an outcome
        without its recommendation. A chain with anything recent stays.
        """
        superseded = session.query(RecommendationModel.supersedes_id).filter(
            RecommendationModel.supersedes_id.isnot(None)
        )
        heads = (
            session.query(RecommendationModel)
            .filter(
                RecommendationModel.created_at < cutoff,
                RecommendationModel.id.notin_(superseded.scalar_subquery()),
            )
            .all()
        )
        expired: list = []
        for head in heads:
            chain = [head.id]
            current = head
            while current.supersedes_id is not None:
                older = session.get(RecommendationModel, current.supersedes_id)
                if older is None:
                    break
                chain.append(older.id)
                current = older
            recent_decision = (
                session.query(RecommendationDecisionModel.id)
                .filter(
                    RecommendationDecisionModel.recommendation_id.in_(chain),
                    RecommendationDecisionModel.decided_at >= cutoff,
                )
                .first()
            )
            recent_outcome = (
                session.query(RecommendationOutcomeModel.id)
                .filter(
                    RecommendationOutcomeModel.recommendation_id.in_(chain),
                    RecommendationOutcomeModel.occurred_at >= cutoff,
                )
                .first()
            )
            if recent_decision is None and recent_outcome is None:
                expired.extend(chain)
        return delete_recommendations(session, expired)


def cited_evidence_ids(session: Session) -> set[str]:
    """Every evidence ref any artifact version cites, lower-cased."""
    return {
        str(item["ref"]).lower()
        for (evidence,) in session.query(ArtifactVersionModel.evidence)
        for item in (evidence or [])
        if isinstance(item, dict) and item.get("ref")
    }


def referenced_ids(session: Session) -> set[str]:
    """Every UUID the action record mentions, lower-cased.

    The executions (their idempotency keys and receipts), the audit trail and
    the outbox's payloads. A draft whose id appears in any of them was part of
    an action, so retention keeps it.
    """
    found: set[str] = set()

    def scan(value: Any) -> None:
        if value is None:
            return
        text = value if isinstance(value, str) else json.dumps(value, default=str)
        found.update(match.lower() for match in _UUID.findall(text))

    for key, receipt in session.query(
        ToolExecutionModel.idempotency_key, ToolExecutionModel.receipt_json
    ):
        scan(key)
        scan(receipt)
    for target, approval in session.query(AuditEventModel.target_ref, AuditEventModel.approval_ref):
        scan(target)
        scan(approval)
    for payload in stored_payloads(session):
        scan(payload)
    return found


__all__ = ["RetentionSweeper", "cited_evidence_ids", "delete_ids", "referenced_ids"]
