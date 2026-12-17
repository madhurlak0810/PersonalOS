"""Deliberate deletion of the user's own data: one application, all email, or everything.

A purge runs in one transaction with the audit entry that records it, so
either the data is gone and the trail says a purge happened, or neither. The
entry names the scope and who ran it -- `purge:application`, `purge:email`,
`purge:all` -- and never what was removed: not the application, not a count,
not a subject line.

- **application**: the application row and everything derived from it -- its
  artifact versions, recruiter messages with their commitments and embeddings,
  status projection, lifecycle events, follow-up checkpoints and the outbox
  events about it, and the ledger's record of it: the outcomes taken from
  it and the follow-up, reply and prep recommendations made for it (the
  posting's verdict stays, without them). The posting stays (it is public and may back another
  application), and so does the audit trail: an approved send is still
  recorded as having happened.
- **email**: every recruiter message stored for the actor's applications, with
  commitments and embeddings, every recruiter-reply draft, and the inbox's
  `email.*` events. Applications stay, in whatever status mail moved them to.
  The mailbox cursor stays too, so the next poll does not import the same
  mail again; disconnect Google (`auth google --revoke`) to stop polling.
- **outcomes**: the actor's recommendation ledger -- every recommendation,
  correction, decision and outcome. Applications and postings stay; the
  ledger starts again empty.
- **all**: every row of every table, the audit trail included, except the
  connection references in `credentials` (references only; `auth google
  --revoke` removes them and their keychain entries) and the users they
  belong to. Then the one audit entry for the purge itself.

`preview` counts what a purge would remove without removing it.
"""

import logging
from collections.abc import Callable
from datetime import datetime
from typing import Any
from uuid import UUID

from sqlalchemy.orm import Session

from personalos.domain.errors import NotFound
from personalos.domain.models import AuditEventResult
from personalos.domain.retention import (
    PURGE_AUDIT_ACTION,
    PurgeReport,
    PurgeScope,
    purge_audit_target,
)
from personalos.persistence.event_inbox import forget_consumed_events_of_type
from personalos.persistence.event_outbox import remove_events_where
from personalos.persistence.models import (
    ApplicationModel,
    ApplicationStatusViewModel,
    ArtifactVersionModel,
    Base,
    CommitmentModel,
    CommunicationEventModel,
    CredentialModel,
    EventLogModel,
    MessageEmbeddingModel,
    PendingCheckpointModel,
    RecommendationDecisionModel,
    RecommendationModel,
    RecommendationOutcomeModel,
    UserModel,
)
from personalos.persistence.recommendations import delete_recommendations
from personalos.persistence.repositories import AuditEventRepository
from personalos.persistence.retention import delete_ids

logger = logging.getLogger(__name__)

#: The prefix of the inbox's event types (`email.received`, ...).
EMAIL_EVENT_PREFIX = "email."

#: Tables a purge of everything leaves alone: connection references, which
#: hold no data of the user's (their secrets are in the keychain).
_KEPT_BY_FULL_PURGE = frozenset({"credentials"})


class DataPurger:
    """Deletes one actor's data on request, and records that it did."""

    def __init__(
        self,
        session_factory: Callable[[], Session],
        *,
        clock: Callable[[], datetime] = datetime.utcnow,
    ):
        """Purge through `session_factory`."""
        self.session_factory = session_factory
        self.clock = clock

    def preview(
        self, scope: PurgeScope, *, user_id: UUID, application_id: UUID | None = None
    ) -> PurgeReport:
        """Count what `purge` would remove. Changes nothing."""
        return self._run(
            scope, user_id=user_id, application_id=application_id, actor=None, dry_run=True
        )

    def purge(
        self,
        scope: PurgeScope,
        *,
        user_id: UUID,
        actor: str,
        application_id: UUID | None = None,
    ) -> PurgeReport:
        """Delete the scope's data and append the audit entry, in one transaction.

        `user_id` is whose data (`actor_user_id(actor)`); an application of
        anyone else's is `NotFound`, exactly like a missing one.
        """
        return self._run(
            scope, user_id=user_id, application_id=application_id, actor=actor, dry_run=False
        )

    def _run(
        self,
        scope: PurgeScope,
        *,
        user_id: UUID,
        application_id: UUID | None,
        actor: str | None,
        dry_run: bool,
    ) -> PurgeReport:
        if scope is PurgeScope.APPLICATION and application_id is None:
            raise ValueError("an application purge needs the application's id")
        report = PurgeReport(scope=scope, dry_run=dry_run)
        session = self.session_factory()
        try:
            if scope is PurgeScope.APPLICATION:
                self._application(session, report, user_id, application_id)
            elif scope is PurgeScope.EMAIL:
                self._email(session, report, user_id)
            elif scope is PurgeScope.OUTCOMES:
                self._outcomes(session, report, user_id)
            else:
                self._everything(session, report)
            if dry_run:
                session.rollback()
                return report
            AuditEventRepository(session).create(
                actor=actor or "unknown",
                action=PURGE_AUDIT_ACTION,
                target_ref=purge_audit_target(scope),
                result=AuditEventResult.SUCCESS.value,
                commit=False,
            )
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()
        # The scope only, as in the audit entry: never what was removed.
        logger.info("purge of %s data completed", scope.value, extra={"purge_scope": scope.value})
        return report

    # ------------------------------------------------------------------
    # Scopes
    # ------------------------------------------------------------------

    def _application(
        self, session: Session, report: PurgeReport, user_id: UUID, application_id: UUID
    ) -> None:
        application = session.get(ApplicationModel, application_id)
        if application is None or application.user_id != user_id:
            raise NotFound(f"application '{application_id}' not found")
        self._messages(session, report, [application_id])
        report.record(
            "artifact_versions",
            _delete_where(
                session, ArtifactVersionModel, ArtifactVersionModel.application_id == application_id
            ),
        )
        report.record(
            "application_status_view",
            _delete_where(
                session,
                ApplicationStatusViewModel,
                ApplicationStatusViewModel.application_id == application_id,
            ),
        )
        session.flush()
        report.record(
            "event_log",
            _delete_where(session, EventLogModel, EventLogModel.aggregate_id == application_id),
        )
        report.record(
            "pending_checkpoints",
            _delete_where(
                session,
                PendingCheckpointModel,
                PendingCheckpointModel.application_id == application_id,
            ),
        )
        report.record(
            "outbox_events",
            remove_events_where(session, lambda _kind, payload: _mentions(payload, application_id)),
        )
        self._ledger_of_application(session, report, user_id, application_id)
        session.flush()
        report.record(
            "applications",
            _delete_where(session, ApplicationModel, ApplicationModel.id == application_id),
        )

    def _ledger_of_application(
        self, session: Session, report: PurgeReport, user_id: UUID, application_id: UUID
    ) -> None:
        """The ledger's record of one application: its outcomes, and the recommendations made for it."""
        report.record(
            "recommendation_outcomes",
            _delete_where(
                session,
                RecommendationOutcomeModel,
                (RecommendationOutcomeModel.application_id == application_id)
                & (RecommendationOutcomeModel.user_id == user_id),
            ),
        )
        made_for = [
            row_id
            for (row_id,) in session.query(RecommendationModel.id).filter(
                RecommendationModel.application_id == application_id,
                RecommendationModel.user_id == user_id,
            )
        ]
        for table, count in delete_recommendations(session, made_for).items():
            report.record(table, count)

    def _outcomes(self, session: Session, report: PurgeReport, user_id: UUID) -> None:
        """The actor's whole recommendation ledger."""
        ids = [
            row_id
            for (row_id,) in session.query(RecommendationModel.id).filter(
                RecommendationModel.user_id == user_id
            )
        ]
        for table, count in delete_recommendations(session, ids).items():
            report.record(table, count)
        # Anything recorded against another's recommendation is not theirs to
        # keep either (there should be none): outcomes and decisions by user.
        report.record(
            "recommendation_outcomes",
            _delete_where(
                session, RecommendationOutcomeModel, RecommendationOutcomeModel.user_id == user_id
            ),
        )
        report.record(
            "recommendation_decisions",
            _delete_where(
                session,
                RecommendationDecisionModel,
                RecommendationDecisionModel.user_id == user_id,
            ),
        )

    def _email(self, session: Session, report: PurgeReport, user_id: UUID) -> None:
        applications = [
            row_id
            for (row_id,) in session.query(ApplicationModel.id).filter(
                ApplicationModel.user_id == user_id
            )
        ]
        self._messages(session, report, applications)
        if applications:
            replies = [
                row_id
                for (row_id,) in session.query(ArtifactVersionModel.id).filter(
                    ArtifactVersionModel.application_id.in_(applications),
                    ArtifactVersionModel.artifact_type == "recruiter_reply",
                )
            ]
            report.record(
                "artifact_versions",
                delete_ids(session, ArtifactVersionModel, ArtifactVersionModel.id, replies),
            )
        report.record(
            "outbox_events",
            remove_events_where(
                session,
                lambda _kind, payload: _belongs_to(payload, user_id),
                type_prefix=EMAIL_EVENT_PREFIX,
            ),
        )
        report.record(
            "consumed_events", forget_consumed_events_of_type(session, EMAIL_EVENT_PREFIX)
        )
        report.record(
            "event_log",
            _delete_where(
                session, EventLogModel, EventLogModel.event_type.like(f"{EMAIL_EVENT_PREFIX}%")
            ),
        )

    def _messages(self, session: Session, report: PurgeReport, applications: list[UUID]) -> None:
        """Recruiter messages of `applications`, with their commitments and embeddings."""
        if not applications:
            return
        messages = [
            row_id
            for (row_id,) in session.query(CommunicationEventModel.id).filter(
                CommunicationEventModel.application_id.in_(applications)
            )
        ]
        report.record(
            "message_embeddings",
            delete_ids(
                session,
                MessageEmbeddingModel,
                MessageEmbeddingModel.communication_event_id,
                messages,
            ),
        )
        report.record(
            "commitments",
            delete_ids(session, CommitmentModel, CommitmentModel.application_id, applications)
            + delete_ids(
                session, CommitmentModel, CommitmentModel.communication_event_id, messages
            ),
        )
        report.record(
            "communication_events",
            delete_ids(session, CommunicationEventModel, CommunicationEventModel.id, messages),
        )

    def _everything(self, session: Session, report: PurgeReport) -> None:
        connected_users = select_user_ids_with_credentials(session)
        for table in reversed(Base.metadata.sorted_tables):
            if table.name in _KEPT_BY_FULL_PURGE:
                continue
            statement = table.delete()
            if table.name == UserModel.__tablename__ and connected_users:
                statement = statement.where(table.c.id.notin_(connected_users))
            report.record(table.name, session.execute(statement).rowcount or 0)
        session.flush()


def select_user_ids_with_credentials(session: Session) -> list[UUID]:
    """Users a connection reference belongs to, which a full purge keeps."""
    return [
        user_id
        for (user_id,) in session.query(CredentialModel.user_id)
        .filter(CredentialModel.user_id.isnot(None))
        .distinct()
    ]


def _delete_where(session: Session, model: Any, condition: Any) -> int:
    return session.query(model).filter(condition).delete(synchronize_session=False)


def _mentions(payload: Any, application_id: UUID) -> bool:
    if not isinstance(payload, dict):
        return False
    target = str(application_id).lower()
    return any(
        str(payload.get(key) or "").lower() == target
        for key in ("application_id", "aggregate_id", "subject_id")
    )


def _belongs_to(payload: Any, user_id: UUID) -> bool:
    """True unless the event names a different user."""
    if not isinstance(payload, dict) or not payload.get("user_id"):
        return True
    return str(payload["user_id"]).lower() == str(user_id).lower()


__all__ = ["EMAIL_EVENT_PREFIX", "DataPurger"]
