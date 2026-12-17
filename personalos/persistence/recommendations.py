"""The recommendation ledger's tables: recommendations, decisions and outcomes.

`SqlRecommendationLedger` is the one place `recommendations`,
`recommendation_decisions` and `recommendation_outcomes` are read and
written, except for the two staging functions below, which run inside a
transaction someone else owns:

- **Recording.** `record` is the Job Search graph's `RecommendationLedger`
  port: each draft is inserted once, keyed by `ledger_dedupe_key`, so a
  retried step or the next run with the same inputs writes nothing.
  `record_action_decisions` records what became of an approval-gated action
  a recommendation proposed -- approved, rejected or expired, and whether it
  then actually ran.
- **Automatic outcomes.** `stage_status_outcome` is called by
  `ApplicationRepository.update_status` and `stage_message_outcome` by the
  recruiter event store, each in the caller's transaction, so an outcome
  commits with the transition or message that caused it and is rolled back
  with it. Each attaches to the application's *originating* recommendation:
  the one an earlier outcome already linked to the application, or else the
  latest verdict on the application's posting. An application no
  recommendation led to records nothing.
- **By hand.** `decide`, `record_outcome` and `correct` are the CLI's and the
  API's, scoped by `access` like every store the API reads through.
- **The sweep.** `sweep` records `ignored` for recommendations left without a
  decision past the window, and `no_response` for submissions nobody
  answered within `no_response_days`.
- **Reads.** `timeline`, `page` and `summary`. A correction chain is read as
  one recommendation: the latest row, with every decision and outcome
  recorded against any row of the chain.

Rows are never updated. A correction is a new row (`supersedes_id`).
"""

import logging
from collections.abc import Callable, Iterable, Sequence
from datetime import datetime, timedelta
from typing import Any
from uuid import UUID, uuid4

from sqlalchemy import func, or_
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from personalos.domain.errors import NotFound, ValidationFailed
from personalos.domain.job_search import Recommendation
from personalos.domain.models import ApplicationStatus, CommunicationEventClassification
from personalos.domain.ownership import Access, owner_of
from personalos.domain.posting_matches import evidence_version as digest_evidence
from personalos.domain.recommendations import (
    DEFAULT_DECISION_WINDOW_DAYS,
    DEFAULT_MIN_SAMPLE_SIZE,
    DEFAULT_NO_RESPONSE_DAYS,
    LEDGER_AUTOMATIC_ACTOR,
    LEDGER_SWEEP_ACTOR,
    MANUAL_DECISIONS,
    MAX_NOTE_CHARS,
    MAX_REASONING_CHARS,
    POSTING_KINDS,
    RESPONSE_OUTCOMES,
    ActionDecision,
    DecisionEntry,
    DecisionKind,
    LedgerEntry,
    OutcomeEntry,
    OutcomeKind,
    OutcomeQuery,
    OutcomeSource,
    OutcomeSummary,
    RecommendationDraft,
    RecommendationKind,
    RecommendationTimeline,
    ReportRow,
    TimelinePage,
    clean_evidence_ids,
    clean_requirements,
    clean_text,
    ledger_dedupe_key,
    outcome_for_classification,
    outcome_for_status,
    score_band,
    status_of,
    summarize,
)
from personalos.persistence.models import (
    EvidenceChunkModel,
    JobPostingModel,
    RecommendationDecisionModel,
    RecommendationModel,
    RecommendationOutcomeModel,
    UserModel,
)

logger = logging.getLogger(__name__)

_POSTING_KIND_VALUES = tuple(kind.value for kind in POSTING_KINDS)


class SqlRecommendationLedger:
    """Reads and writes the recommendation ledger."""

    def __init__(
        self,
        session_factory: Callable[[], Session],
        *,
        clock: Callable[[], datetime] = datetime.utcnow,
        decision_window_days: int = DEFAULT_DECISION_WINDOW_DAYS,
        no_response_days: int = DEFAULT_NO_RESPONSE_DAYS,
        min_sample_size: int = DEFAULT_MIN_SAMPLE_SIZE,
    ):
        """Bind the database, the clock, and the windows and sample size the report uses."""
        if decision_window_days < 1 or no_response_days < 1:
            raise ValueError("the decision and no-response windows must be at least one day")
        if min_sample_size < 1:
            raise ValueError("the minimum sample size must be at least 1")
        self.session_factory = session_factory
        self.clock = clock
        self.decision_window = timedelta(days=decision_window_days)
        self.no_response_window = timedelta(days=no_response_days)
        self.min_sample_size = min_sample_size

    # --- Recording (the graph's port) -------------------------------------------------

    def record(self, drafts: Sequence[RecommendationDraft]) -> list[UUID]:
        """Store each draft once. Returns the id each draft is stored under, new or existing.

        One transaction for the lot; a draft that loses an insert race to a
        concurrent writer of the same recommendation is read back instead.
        """
        if not drafts:
            return []
        session = self.session_factory()
        try:
            ids = [self._record_one(session, draft) for draft in drafts]
            session.commit()
            return ids
        except IntegrityError:
            session.rollback()
            # A concurrent run recorded some of the same verdicts first: go
            # one at a time, each keeping whichever row won.
            return [self._record_alone(draft) for draft in drafts]
        finally:
            session.close()

    def _record_alone(self, draft: RecommendationDraft) -> UUID:
        session = self.session_factory()
        try:
            row_id = self._record_one(session, draft)
            session.commit()
            return row_id
        except IntegrityError:
            session.rollback()
            existing = _by_dedupe_key(session, self._dedupe_key(session, draft))
            if existing is None:  # pragma: no cover - a unique violation implies a row
                raise
            return existing.id
        finally:
            session.close()

    def _dedupe_key(self, session: Session, draft: RecommendationDraft) -> str:
        return ledger_dedupe_key(
            user_id=draft.user_id,
            kind=draft.kind,
            subject_key=draft.subject_key,
            scorer_version=draft.scorer_version,
            profile_version=draft.profile_version,
            evidence_version=draft.evidence_version or _evidence_version(session, draft.user_id),
        )

    def _record_one(self, session: Session, draft: RecommendationDraft) -> UUID:
        evidence = draft.evidence_version or _evidence_version(session, draft.user_id)
        key = ledger_dedupe_key(
            user_id=draft.user_id,
            kind=draft.kind,
            subject_key=draft.subject_key,
            scorer_version=draft.scorer_version,
            profile_version=draft.profile_version,
            evidence_version=evidence,
        )
        existing = _by_dedupe_key(session, key)
        if existing is not None:
            return existing.id
        _ensure_user(session, draft.user_id)
        job_posting_id = draft.job_posting_id
        if job_posting_id is None and draft.posting_key:
            job_posting_id = (
                session.query(JobPostingModel.id)
                .filter(JobPostingModel.dedupe_key == draft.posting_key)
                .scalar()
            )
        row = RecommendationModel(
            id=uuid4(),
            user_id=draft.user_id,
            actor_id=draft.actor_id,
            workflow_id=draft.workflow_id,
            job_posting_id=job_posting_id,
            application_id=draft.application_id,
            action_id=draft.action_id,
            subject_key=draft.subject_key[:255],
            kind=draft.kind.value,
            band=draft.band.value if draft.band else None,
            score=draft.score,
            components={str(name): float(value) for name, value in draft.components.items()},
            reasoning_summary=clean_text(draft.reasoning_summary, MAX_REASONING_CHARS),
            evidence_ids=list(clean_evidence_ids(draft.evidence_ids)),
            missing_requirements=list(clean_requirements(draft.missing_requirements)),
            scorer_version=_cut(draft.scorer_version, 100),
            profile_version=draft.profile_version,
            evidence_version=_cut(evidence, 64),
            model=_cut(draft.model, 255),
            provider=_cut(draft.provider, 64),
            board=_cut(draft.board, 255),
            source=_cut(draft.source, 64),
            company=_cut(clean_text(draft.company, 255), 255),
            dedupe_key=key,
            created_at=self.clock(),
        )
        session.add(row)
        session.flush()
        logger.info(
            "recorded %s recommendation %s",
            draft.kind.value,
            row.id,
            extra={"recommendation_id": str(row.id), "recommendation_kind": draft.kind.value},
        )
        return row.id

    def record_action_decisions(self, decisions: Sequence[ActionDecision]) -> int:
        """Record what became of approval-gated actions recommendations proposed.

        A submission names its recommendation by the posting's content key;
        every other action by its own id. An action no recommendation
        proposed is skipped. Recording the same action twice records it once.
        Returns how many decisions were written.
        """
        written = 0
        session = self.session_factory()
        try:
            for item in decisions:
                row = _recommendation_for_action(session, item)
                if row is None:
                    continue
                # Keyed by whether it ran too: a retry of an action that
                # failed the first time adds the decision that it ran.
                ran = bool(item.executed and item.decision is DecisionKind.ACCEPTED)
                key = f"action:{item.action_id}:{'ran' if ran else 'not-run'}"
                if _decision_by_key(session, key) is not None:
                    continue
                session.add(
                    RecommendationDecisionModel(
                        id=uuid4(),
                        recommendation_id=row.id,
                        user_id=row.user_id,
                        decision=item.decision.value,
                        approval_id=item.approval_id,
                        action_id=item.action_id,
                        executed=ran,
                        decided_by=_cut(item.decided_by, 255),
                        dedupe_key=key,
                        decided_at=item.decided_at or self.clock(),
                        created_at=self.clock(),
                    )
                )
                session.flush()
                written += 1
            session.commit()
            return written
        except IntegrityError:
            # A retried node raced its own first attempt; that one's rows stand.
            session.rollback()
            return 0
        finally:
            session.close()

    # --- By hand ----------------------------------------------------------------------

    def decide(
        self,
        recommendation_id: UUID,
        decision: DecisionKind,
        *,
        access: Access,
        actor: str,
        note: str | None = None,
    ) -> RecommendationTimeline:
        """Record a person accepting or rejecting a recommendation.

        Ignored and expired are recorded by the system, not by hand. An
        acceptance is not completion: the recommendation completes when its
        action runs or the application goes in.
        """
        if decision not in MANUAL_DECISIONS:
            raise ValidationFailed(
                f"a decision recorded by hand is accepted or rejected, not {decision.value}"
            )
        session = self.session_factory()
        try:
            row = self._owned(session, recommendation_id, access)
            now = self.clock()
            session.add(
                RecommendationDecisionModel(
                    id=uuid4(),
                    recommendation_id=row.id,
                    user_id=row.user_id,
                    decision=decision.value,
                    executed=False,
                    decided_by=_cut(actor, 255),
                    note=clean_text(note, MAX_NOTE_CHARS),
                    dedupe_key=f"manual:{uuid4()}",
                    decided_at=now,
                    created_at=now,
                )
            )
            session.commit()
            return _timeline(session, row)
        finally:
            session.close()

    def record_outcome(
        self,
        recommendation_id: UUID,
        outcome: OutcomeKind,
        *,
        access: Access,
        actor: str,
        occurred_at: datetime | None = None,
        note: str | None = None,
        application_id: UUID | None = None,
    ) -> RecommendationTimeline:
        """Record something that happened off-system: a phone screen, a referral's answer."""
        session = self.session_factory()
        try:
            row = self._owned(session, recommendation_id, access)
            now = self.clock()
            if occurred_at is not None and occurred_at > now + timedelta(minutes=5):
                raise ValidationFailed("an outcome cannot have happened in the future")
            session.add(
                RecommendationOutcomeModel(
                    id=uuid4(),
                    recommendation_id=row.id,
                    user_id=row.user_id,
                    application_id=application_id or _linked_application(session, row),
                    outcome=outcome.value,
                    source=OutcomeSource.MANUAL.value,
                    note=clean_text(note, MAX_NOTE_CHARS),
                    recorded_by=_cut(actor, 255),
                    dedupe_key=f"manual:{uuid4()}",
                    occurred_at=occurred_at or now,
                    created_at=now,
                )
            )
            session.commit()
            return _timeline(session, row)
        finally:
            session.close()

    def correct(
        self,
        recommendation_id: UUID,
        *,
        access: Access,
        actor: str,
        note: str,
        kind: RecommendationKind | None = None,
        band: Recommendation | None = None,
        reasoning_summary: str | None = None,
    ) -> RecommendationTimeline:
        """Correct a recommendation: a new row that supersedes it. The old row is not touched.

        Only the latest row of a chain can be corrected, so a chain never
        forks. What is not given is carried over from the row corrected.
        """
        cleaned_note = clean_text(note, MAX_NOTE_CHARS)
        if not cleaned_note:
            raise ValidationFailed("a correction needs a note saying what was wrong")
        session = self.session_factory()
        try:
            old = self._owned(session, recommendation_id, access)
            newer = _superseded_by(session, old.id)
            if newer is not None:
                raise ValidationFailed(
                    f"recommendation '{old.id}' was already corrected by '{newer}'; "
                    "correct the latest one",
                    details={"superseded_by": str(newer)},
                )
            new_kind = kind or RecommendationKind(old.kind)
            new_band = band.value if band else old.band
            if new_kind in POSTING_KINDS and band is None and kind is not None:
                new_band = new_kind.value.upper()
            now = self.clock()
            row = RecommendationModel(
                id=uuid4(),
                user_id=old.user_id,
                actor_id=_cut(actor, 255),
                workflow_id=old.workflow_id,
                job_posting_id=old.job_posting_id,
                application_id=old.application_id,
                action_id=old.action_id,
                subject_key=old.subject_key,
                kind=new_kind.value,
                band=new_band,
                score=old.score,
                components=dict(old.components or {}),
                reasoning_summary=(
                    clean_text(reasoning_summary, MAX_REASONING_CHARS)
                    if reasoning_summary is not None
                    else old.reasoning_summary
                ),
                evidence_ids=list(old.evidence_ids or []),
                missing_requirements=list(old.missing_requirements or []),
                scorer_version=old.scorer_version,
                profile_version=old.profile_version,
                evidence_version=old.evidence_version,
                model=old.model,
                provider=old.provider,
                board=old.board,
                source=old.source,
                company=old.company,
                supersedes_id=old.id,
                correction_note=cleaned_note,
                dedupe_key=uuid4().hex + uuid4().hex,
                created_at=now,
            )
            session.add(row)
            session.commit()
            return _timeline(session, row)
        finally:
            session.close()

    # --- Reads ------------------------------------------------------------------------

    def timeline(self, recommendation_id: UUID, *, access: Access) -> RecommendationTimeline | None:
        """One recommendation and everything that followed it, or `None` if `access` cannot see it."""
        session = self.session_factory()
        try:
            row = session.get(RecommendationModel, recommendation_id)
            if row is None or not _visible(row, access):
                return None
            return _timeline(session, row)
        finally:
            session.close()

    def page(self, query: OutcomeQuery, *, access: Access) -> TimelinePage:
        """The latest recommendations `access` may see that `query` selects, newest first.

        Each correction chain is listed once, as its latest row.
        """
        session = self.session_factory()
        try:
            rows = self._heads(session, query, access)
            total = len(rows)
            window = rows[query.offset : query.offset + query.limit]
            timelines = [_timeline(session, row) for row in window]
            end = query.offset + len(timelines)
            return TimelinePage(
                timelines=timelines,
                total=total,
                limit=query.limit,
                offset=query.offset,
                next_offset=end if end < total else None,
            )
        finally:
            session.close()

    def summary(
        self, query: OutcomeQuery, *, access: Access, min_sample_size: int | None = None
    ) -> OutcomeSummary:
        """The outcome report over what `query` selects, every rate beside its count."""
        session = self.session_factory()
        try:
            rows = self._heads(session, query, access)
            report_rows = [_report_row(session, row) for row in rows]
            return summarize(
                report_rows,
                min_sample=min_sample_size or self.min_sample_size,
                now=self.clock(),
            )
        finally:
            session.close()

    def _heads(
        self, session: Session, query: OutcomeQuery, access: Access
    ) -> list[RecommendationModel]:
        """The latest row of every chain `query` selects, newest first."""
        owner = owner_of(access)
        superseded = session.query(RecommendationModel.supersedes_id).filter(
            RecommendationModel.supersedes_id.isnot(None)
        )
        if owner is not None:
            superseded = superseded.filter(RecommendationModel.user_id == owner)
        rows = session.query(RecommendationModel).filter(
            RecommendationModel.id.notin_(superseded.scalar_subquery())
        )
        if owner is not None:
            rows = rows.filter(RecommendationModel.user_id == owner)
        if query.since is not None:
            rows = rows.filter(RecommendationModel.created_at >= query.since)
        if query.until is not None:
            rows = rows.filter(RecommendationModel.created_at < query.until)
        if query.kinds:
            rows = rows.filter(RecommendationModel.kind.in_([kind.value for kind in query.kinds]))
        if query.bands:
            rows = rows.filter(RecommendationModel.band.in_([band.value for band in query.bands]))
        if query.board:
            wanted = query.board.strip().lower()
            rows = rows.filter(
                or_(
                    func.lower(RecommendationModel.board) == wanted,
                    func.lower(RecommendationModel.source) == wanted,
                )
            )
        if query.company:
            rows = rows.filter(
                func.lower(RecommendationModel.company) == query.company.strip().lower()
            )
        ordered = rows.order_by(RecommendationModel.created_at.desc(), RecommendationModel.id).all()
        if query.score_bands:
            wanted_bands = set(query.score_bands)
            ordered = [row for row in ordered if score_band(row.score) in wanted_bands]
        return ordered

    def _owned(
        self, session: Session, recommendation_id: UUID, access: Access
    ) -> RecommendationModel:
        row = session.get(RecommendationModel, recommendation_id)
        if row is None or not _visible(row, access):
            raise NotFound(
                f"recommendation '{recommendation_id}' not found",
                details={"recommendation_id": str(recommendation_id)},
            )
        return row

    # --- The sweep --------------------------------------------------------------------

    def sweep(self) -> dict[str, int]:
        """Record what silence means: ignored recommendations, unanswered applications."""
        return {"ignored": self.expire_ignored(), "no_response": self.mark_no_response()}

    def expire_ignored(self) -> int:
        """Record `ignored` for every latest recommendation with no decision past the window.

        One with an outcome already (the application went in without a
        decision on file) is not ignored: something was done with it.
        """
        now = self.clock()
        cutoff = now - self.decision_window
        session = self.session_factory()
        try:
            decided = session.query(RecommendationDecisionModel.recommendation_id)
            with_outcome = session.query(RecommendationOutcomeModel.recommendation_id)
            superseded = session.query(RecommendationModel.supersedes_id).filter(
                RecommendationModel.supersedes_id.isnot(None)
            )
            candidates = (
                session.query(RecommendationModel)
                .filter(
                    RecommendationModel.created_at < cutoff,
                    RecommendationModel.id.notin_(decided.scalar_subquery()),
                    RecommendationModel.id.notin_(with_outcome.scalar_subquery()),
                    RecommendationModel.id.notin_(superseded.scalar_subquery()),
                )
                .all()
            )
            count = 0
            for row in candidates:
                # A decision on an earlier row of the chain is a decision on this one.
                chain = _chain_ids(session, row)
                if (
                    session.query(RecommendationDecisionModel.id)
                    .filter(RecommendationDecisionModel.recommendation_id.in_(chain))
                    .first()
                    is not None
                ):
                    continue
                session.add(
                    RecommendationDecisionModel(
                        id=uuid4(),
                        recommendation_id=row.id,
                        user_id=row.user_id,
                        decision=DecisionKind.IGNORED.value,
                        executed=False,
                        decided_by=LEDGER_SWEEP_ACTOR,
                        dedupe_key=f"ignored:{row.id}",
                        decided_at=now,
                        created_at=now,
                    )
                )
                count += 1
            session.commit()
            return count
        except IntegrityError:
            session.rollback()
            return 0
        finally:
            session.close()

    def mark_no_response(self) -> int:
        """Record `no_response` for submissions with no response within the window."""
        now = self.clock()
        cutoff = now - self.no_response_window
        responded = [kind.value for kind in RESPONSE_OUTCOMES]
        session = self.session_factory()
        try:
            submitted = (
                session.query(RecommendationOutcomeModel)
                .filter(
                    RecommendationOutcomeModel.outcome == OutcomeKind.APPLICATION_SUBMITTED.value,
                    RecommendationOutcomeModel.occurred_at < cutoff,
                )
                .all()
            )
            count = 0
            seen: set[UUID] = set()
            for outcome in submitted:
                if outcome.recommendation_id in seen:
                    continue
                seen.add(outcome.recommendation_id)
                row = session.get(RecommendationModel, outcome.recommendation_id)
                chain = _chain_ids(session, _head(session, row))
                closed = (
                    session.query(RecommendationOutcomeModel.id)
                    .filter(
                        RecommendationOutcomeModel.recommendation_id.in_(chain),
                        RecommendationOutcomeModel.outcome.in_(
                            [
                                *responded,
                                OutcomeKind.NO_RESPONSE.value,
                                OutcomeKind.WITHDRAWN.value,
                            ]
                        ),
                    )
                    .first()
                )
                if closed is not None:
                    continue
                session.add(
                    RecommendationOutcomeModel(
                        id=uuid4(),
                        recommendation_id=outcome.recommendation_id,
                        user_id=outcome.user_id,
                        application_id=outcome.application_id,
                        outcome=OutcomeKind.NO_RESPONSE.value,
                        source=OutcomeSource.SWEEP.value,
                        recorded_by=LEDGER_SWEEP_ACTOR,
                        dedupe_key=f"no_response:{outcome.recommendation_id}",
                        occurred_at=now,
                        created_at=now,
                    )
                )
                count += 1
            session.commit()
            return count
        except IntegrityError:
            session.rollback()
            return 0
        finally:
            session.close()


# --- Automatic outcomes, in someone else's transaction -------------------------------------


def stage_status_outcome(
    session: Session,
    *,
    application_id: UUID,
    user_id: UUID,
    job_posting_id: UUID | None,
    status: ApplicationStatus,
    source_ref: str,
    occurred_at: datetime,
) -> RecommendationOutcomeModel | None:
    """Stage the outcome an application reaching `status` means. Does not commit.

    Called by `ApplicationRepository.update_status`, the one path a status
    changes by. Records nothing for a status that is not an outcome, for an
    application no recommendation led to, or for an outcome its
    recommendation already has.
    """
    outcome = outcome_for_status(status)
    if outcome is None:
        return None
    return _stage_automatic(
        session,
        application_id=application_id,
        user_id=user_id,
        job_posting_id=job_posting_id,
        outcome=outcome,
        source=OutcomeSource.LIFECYCLE,
        source_ref=source_ref,
        occurred_at=occurred_at,
    )


def stage_message_outcome(
    session: Session,
    *,
    application_id: UUID,
    user_id: UUID,
    job_posting_id: UUID | None,
    classification: CommunicationEventClassification,
    source_ref: str,
    occurred_at: datetime,
) -> RecommendationOutcomeModel | None:
    """Stage the outcome a classified recruiter message means. Does not commit.

    Only the classification and ids are read: never the message itself.
    """
    outcome = outcome_for_classification(classification)
    if outcome is None:
        return None
    return _stage_automatic(
        session,
        application_id=application_id,
        user_id=user_id,
        job_posting_id=job_posting_id,
        outcome=outcome,
        source=OutcomeSource.RECRUITER_EVENT,
        source_ref=source_ref,
        occurred_at=occurred_at,
    )


def _stage_automatic(
    session: Session,
    *,
    application_id: UUID,
    user_id: UUID,
    job_posting_id: UUID | None,
    outcome: OutcomeKind,
    source: OutcomeSource,
    source_ref: str,
    occurred_at: datetime,
) -> RecommendationOutcomeModel | None:
    origin = originating_recommendation(
        session, user_id=user_id, application_id=application_id, job_posting_id=job_posting_id
    )
    if origin is None:
        return None
    chain = _chain_ids(session, origin)
    # The first sign of each stage is what the report counts; a status change
    # and the message that caused it are one interview, not two. Keyed by the
    # source row as well, so two transactions racing never collide on a key
    # and roll back the transition they ride on.
    already = (
        session.query(RecommendationOutcomeModel.id)
        .filter(
            RecommendationOutcomeModel.recommendation_id.in_(chain),
            RecommendationOutcomeModel.outcome == outcome.value,
            RecommendationOutcomeModel.application_id == application_id,
        )
        .first()
    )
    if already is not None:
        return None
    row = RecommendationOutcomeModel(
        id=uuid4(),
        recommendation_id=origin.id,
        user_id=user_id,
        application_id=application_id,
        outcome=outcome.value,
        source=source.value,
        source_ref=source_ref[:255],
        recorded_by=LEDGER_AUTOMATIC_ACTOR,
        dedupe_key=f"auto:{source_ref}:{outcome.value}"[:255],
        occurred_at=occurred_at,
        created_at=datetime.utcnow(),
    )
    session.add(row)
    session.flush()
    return row


def originating_recommendation(
    session: Session, *, user_id: UUID, application_id: UUID, job_posting_id: UUID | None
) -> RecommendationModel | None:
    """The recommendation an application's outcomes belong to, as its latest correction.

    The one an earlier outcome already linked to the application; otherwise
    the latest verdict (apply, maybe or skip) on its posting for this user.
    """
    linked = (
        session.query(RecommendationOutcomeModel.recommendation_id)
        .filter(
            RecommendationOutcomeModel.application_id == application_id,
            RecommendationOutcomeModel.user_id == user_id,
        )
        .order_by(RecommendationOutcomeModel.occurred_at)
        .first()
    )
    if linked is not None:
        row = session.get(RecommendationModel, linked[0])
        return None if row is None else _head(session, row)
    if job_posting_id is None:
        return None
    candidates = (
        session.query(RecommendationModel)
        .filter(
            RecommendationModel.user_id == user_id,
            RecommendationModel.job_posting_id == job_posting_id,
            RecommendationModel.kind.in_(_POSTING_KIND_VALUES),
        )
        .order_by(RecommendationModel.created_at.desc(), RecommendationModel.id)
        .first()
    )
    return None if candidates is None else _head(session, candidates)


# --- Helpers ------------------------------------------------------------------------------


def _cut(value: str | None, limit: int) -> str | None:
    return None if value is None else str(value)[:limit]


def _visible(row: RecommendationModel, access: Access) -> bool:
    owner = owner_of(access)
    return owner is None or row.user_id == owner


def _ensure_user(session: Session, user_id: UUID) -> None:
    if session.get(UserModel, user_id) is None:
        session.add(UserModel(id=user_id))
        session.flush()


def _evidence_version(session: Session, user_id: UUID) -> str:
    rows = session.query(
        EvidenceChunkModel.id,
        EvidenceChunkModel.embedding_model,
        EvidenceChunkModel.embedding_version,
    ).filter(EvidenceChunkModel.user_id == user_id, EvidenceChunkModel.retired_at.is_(None))
    return digest_evidence((str(chunk_id), model, version) for chunk_id, model, version in rows)


def _by_dedupe_key(session: Session, key: str) -> RecommendationModel | None:
    return session.query(RecommendationModel).filter(RecommendationModel.dedupe_key == key).first()


def _decision_by_key(session: Session, key: str) -> RecommendationDecisionModel | None:
    return (
        session.query(RecommendationDecisionModel)
        .filter(RecommendationDecisionModel.dedupe_key == key)
        .first()
    )


def _superseded_by(session: Session, recommendation_id: UUID) -> UUID | None:
    found = (
        session.query(RecommendationModel.id)
        .filter(RecommendationModel.supersedes_id == recommendation_id)
        .order_by(RecommendationModel.created_at)
        .first()
    )
    return None if found is None else found[0]


def _head(session: Session, row: RecommendationModel) -> RecommendationModel:
    """The latest correction of `row` (itself when uncorrected)."""
    current = row
    for _ in range(100):  # a chain is short; the bound only guards a cycle
        newer = (
            session.query(RecommendationModel)
            .filter(RecommendationModel.supersedes_id == current.id)
            .order_by(RecommendationModel.created_at.desc())
            .first()
        )
        if newer is None:
            return current
        current = newer
    return current


def _chain_ids(session: Session, row: RecommendationModel) -> list[UUID]:
    """`row` and every row it (transitively) corrects."""
    ids = [row.id]
    current = row
    for _ in range(100):
        if current.supersedes_id is None:
            break
        older = session.get(RecommendationModel, current.supersedes_id)
        if older is None:
            break
        ids.append(older.id)
        current = older
    return ids


def _linked_application(session: Session, row: RecommendationModel) -> UUID | None:
    if row.application_id is not None:
        return row.application_id
    found = (
        session.query(RecommendationOutcomeModel.application_id)
        .filter(
            RecommendationOutcomeModel.recommendation_id.in_(_chain_ids(session, row)),
            RecommendationOutcomeModel.application_id.isnot(None),
        )
        .order_by(RecommendationOutcomeModel.occurred_at)
        .first()
    )
    return None if found is None else found[0]


def _recommendation_for_action(
    session: Session, item: ActionDecision
) -> RecommendationModel | None:
    if item.kind in POSTING_KINDS:
        if not item.subject_key:
            return None
        row = (
            session.query(RecommendationModel)
            .filter(
                RecommendationModel.user_id == item.user_id,
                RecommendationModel.subject_key == item.subject_key,
                RecommendationModel.kind.in_(_POSTING_KIND_VALUES),
            )
            .order_by(RecommendationModel.created_at.desc(), RecommendationModel.id)
            .first()
        )
    else:
        row = (
            session.query(RecommendationModel)
            .filter(
                RecommendationModel.user_id == item.user_id,
                RecommendationModel.action_id == item.action_id,
            )
            .order_by(RecommendationModel.created_at.desc())
            .first()
        )
    return None if row is None else _head(session, row)


def _entry(row: RecommendationModel) -> LedgerEntry:
    return LedgerEntry(
        recommendation_id=row.id,
        kind=RecommendationKind(row.kind),
        band=Recommendation(row.band) if row.band else None,
        score=row.score,
        score_band=score_band(row.score),
        components=dict(row.components or {}),
        reasoning_summary=row.reasoning_summary,
        evidence_ids=tuple(row.evidence_ids or ()),
        missing_requirements=tuple(row.missing_requirements or ()),
        workflow_id=row.workflow_id,
        job_posting_id=row.job_posting_id,
        application_id=row.application_id,
        action_ref=row.action_id,
        scorer_version=row.scorer_version,
        profile_version=row.profile_version,
        evidence_version=row.evidence_version,
        model=row.model,
        provider=row.provider,
        board=row.board,
        source=row.source,
        company=row.company,
        supersedes_id=row.supersedes_id,
        correction_note=row.correction_note,
        created_at=row.created_at,
    )


def _decisions(session: Session, chain: Iterable[UUID]) -> tuple[DecisionEntry, ...]:
    rows = (
        session.query(RecommendationDecisionModel)
        .filter(RecommendationDecisionModel.recommendation_id.in_(list(chain)))
        .order_by(RecommendationDecisionModel.decided_at, RecommendationDecisionModel.created_at)
        .all()
    )
    return tuple(
        DecisionEntry(
            decision_id=row.id,
            decision=DecisionKind(row.decision),
            approval_id=row.approval_id,
            action_ref=row.action_id,
            executed=bool(row.executed),
            decided_by=row.decided_by,
            note=row.note,
            decided_at=row.decided_at,
        )
        for row in rows
    )


def _outcomes(session: Session, chain: Iterable[UUID]) -> tuple[OutcomeEntry, ...]:
    rows = (
        session.query(RecommendationOutcomeModel)
        .filter(RecommendationOutcomeModel.recommendation_id.in_(list(chain)))
        .order_by(RecommendationOutcomeModel.occurred_at, RecommendationOutcomeModel.created_at)
        .all()
    )
    return tuple(
        OutcomeEntry(
            outcome_id=row.id,
            outcome=OutcomeKind(row.outcome),
            source=OutcomeSource(row.source),
            application_id=row.application_id,
            note=row.note,
            recorded_by=row.recorded_by,
            occurred_at=row.occurred_at,
        )
        for row in rows
    )


def _timeline(session: Session, row: RecommendationModel) -> RecommendationTimeline:
    chain = _chain_ids(session, row)
    decisions = _decisions(session, chain)
    outcomes = _outcomes(session, chain)
    return RecommendationTimeline(
        recommendation=_entry(row),
        status=status_of(decisions, outcomes),
        decisions=decisions,
        outcomes=outcomes,
        superseded_by=_superseded_by(session, row.id),
    )


def _report_row(session: Session, row: RecommendationModel) -> ReportRow:
    chain = _chain_ids(session, row)
    return ReportRow(
        entry=_entry(row), decisions=_decisions(session, chain), outcomes=_outcomes(session, chain)
    )


def delete_recommendations(session: Session, ids: Sequence[UUID]) -> dict[str, int]:
    """Delete recommendations, every correction of them, and their decisions and outcomes.

    For retention and purges. A correction of a deleted row is deleted with
    it, so no row is left naming one that is gone. Does not commit.
    """
    doomed: set[UUID] = set(ids)
    frontier = list(doomed)
    while frontier:
        newer = [
            row_id
            for (row_id,) in session.query(RecommendationModel.id).filter(
                RecommendationModel.supersedes_id.in_(frontier)
            )
            if row_id not in doomed
        ]
        doomed.update(newer)
        frontier = newer
    if not doomed:
        return {"recommendation_decisions": 0, "recommendation_outcomes": 0, "recommendations": 0}
    listed = list(doomed)
    removed: dict[str, Any] = {
        "recommendation_decisions": session.query(RecommendationDecisionModel)
        .filter(RecommendationDecisionModel.recommendation_id.in_(listed))
        .delete(synchronize_session=False),
        "recommendation_outcomes": session.query(RecommendationOutcomeModel)
        .filter(RecommendationOutcomeModel.recommendation_id.in_(listed))
        .delete(synchronize_session=False),
    }
    session.flush()
    removed["recommendations"] = (
        session.query(RecommendationModel)
        .filter(RecommendationModel.id.in_(listed))
        .delete(synchronize_session=False)
    )
    return removed


__all__ = [
    "SqlRecommendationLedger",
    "delete_recommendations",
    "originating_recommendation",
    "stage_message_outcome",
    "stage_status_outcome",
]
