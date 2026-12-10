"""`posting_matches`: each candidate's scored matches, kept as postings come and go.

`SqlPostingMatchStore` is the one place that table is read and written:

- **Inputs.** Who is matched (every candidate with a profile, at its latest
  version), the version of each candidate's evidence
  (`personalos.domain.posting_matches.evidence_version` over their active
  chunks), and the stored posting a match is about.
- **Writes.** `stage` writes one match in the caller's transaction -- the
  match consumer's, so the match and its inbox row commit together
  (`IdempotentConsumer`). A match is keyed by its inputs; a second write of
  the same key updates the row (a posting whose content or extractor changed),
  and the row written becomes the posting's `current` one for that candidate.
  `stage_closed` and `stage_reopened` follow the posting's lifecycle.
- **Reads.** `page` is the candidate's listing, scoped by `access` in its own
  query like every store the API reads through. `stored_match` is what a Job
  Search run reads instead of scoring again.
- **The digest.** `digest` stages one `postings.matched` event per candidate
  with the APPLY and MAYBE matches no digest has listed yet, and marks them
  listed, in one transaction. It writes nothing anywhere but the outbox.
"""

import logging
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any
from uuid import UUID, uuid4

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from personalos.domain.events import EventEnvelope
from personalos.domain.job_search import JobMatch, SearchProfile
from personalos.domain.ownership import Access, owner_of
from personalos.domain.posting_matches import (
    DIGEST_RECOMMENDATIONS,
    EVIDENCE_EXCERPT_CHARS,
    MATCH_EVENT_SOURCE,
    POSTINGS_MATCHED_EVENT,
    CitedEvidence,
    DigestEntry,
    MatchInputs,
    MatchState,
    PostingMatch,
    PostingMatchPage,
    PostingMatchQuery,
    evidence_version,
)
from personalos.observability import metrics
from personalos.observability.metrics import Metric
from personalos.persistence.event_outbox import stage_event
from personalos.persistence.models import (
    CandidateProfileModel,
    EvidenceChunkModel,
    JobPostingEmbeddingModel,
    JobPostingModel,
    PostingMatchModel,
)
from personalos.persistence.repositories import EvidenceChunkRepository
from personalos.persistence.search_profiles import search_profile_from_row

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class StoredPosting:
    """A catalog row, as matching reads it: identity, raw payload and lifecycle."""

    job_posting_id: UUID
    source: str
    raw: dict[str, Any]
    content_hash: str | None
    content_version: int
    closed_at: datetime | None


@dataclass(frozen=True)
class CurrentMatch:
    """The match a candidate currently sees for a posting, and what it was scored from."""

    match_id: UUID
    job_posting_id: UUID
    inputs: MatchInputs
    content_hash: str | None
    closed: bool

    def is_current_for(self, inputs: MatchInputs, content_hash: str | None) -> bool:
        """Whether scoring again under `inputs` and this content would change nothing."""
        return self.inputs == inputs and self.content_hash == content_hash


@dataclass(frozen=True)
class MatchOutcome:
    """What evaluating one posting for one candidate decided.

    With a `match`, store it under `inputs`. Without one, the posting is no
    longer a candidate for this candidate (the profile now filters it out):
    their current match for it, if any, stops being current.
    """

    user_id: UUID
    job_posting_id: UUID
    inputs: MatchInputs
    content_hash: str | None = None
    content_version: int = 1
    match: JobMatch | None = None


@dataclass(frozen=True)
class MatchDigest:
    """One `postings.matched` digest that was staged."""

    user_id: UUID
    since: datetime | None
    entries: tuple[DigestEntry, ...]


class SqlPostingMatchStore:
    """Reads and writes `posting_matches`, and the inputs a match is computed from."""

    def __init__(
        self,
        session_factory: Callable[[], Session],
        *,
        clock: Callable[[], datetime] = datetime.utcnow,
    ):
        """Initialize with a callable returning a SQLAlchemy `Session`."""
        self.session_factory = session_factory
        self.clock = clock

    # --- Inputs ----------------------------------------------------------------

    def candidates(self) -> list[SearchProfile]:
        """Every candidate with a profile, at its latest version, in user order."""
        session = self.session_factory()
        try:
            latest = (
                select(
                    CandidateProfileModel.user_id,
                    func.max(CandidateProfileModel.profile_version).label("version"),
                )
                .group_by(CandidateProfileModel.user_id)
                .subquery()
            )
            rows = (
                session.query(CandidateProfileModel)
                .join(
                    latest,
                    (CandidateProfileModel.user_id == latest.c.user_id)
                    & (CandidateProfileModel.profile_version == latest.c.version),
                )
                .order_by(CandidateProfileModel.user_id)
                .all()
            )
            return [search_profile_from_row(row) for row in rows]
        finally:
            session.close()

    def profile(self, user_id: UUID) -> SearchProfile | None:
        """The candidate's latest profile, or `None` without one."""
        session = self.session_factory()
        try:
            row = (
                session.query(CandidateProfileModel)
                .filter(CandidateProfileModel.user_id == user_id)
                .order_by(CandidateProfileModel.profile_version.desc())
                .first()
            )
            return None if row is None else search_profile_from_row(row)
        finally:
            session.close()

    def evidence_version(self, user_id: UUID) -> str:
        """The version of the candidate's evidence on file now."""
        session = self.session_factory()
        try:
            return _evidence_version(session, user_id)
        finally:
            session.close()

    def posting(self, job_posting_id: UUID) -> StoredPosting | None:
        """The stored posting, or `None` if there is no such row (purged)."""
        session = self.session_factory()
        try:
            row = session.get(JobPostingModel, job_posting_id)
            return None if row is None else _stored_posting(row)
        finally:
            session.close()

    def posting_id(self, posting_key: str) -> UUID | None:
        """The catalog row a posting resolves to (`NormalizedPosting.posting_key`)."""
        session = self.session_factory()
        try:
            return (
                session.query(JobPostingModel.id)
                .filter(JobPostingModel.dedupe_key == posting_key)
                .scalar()
            )
        finally:
            session.close()

    def recent_postings(self, since: datetime) -> list[StoredPosting]:
        """Open postings a crawl listed at or after `since`, newest first."""
        session = self.session_factory()
        try:
            rows = (
                session.query(JobPostingModel)
                .filter(
                    JobPostingModel.closed_at.is_(None),
                    JobPostingModel.last_seen_at >= since,
                )
                .order_by(JobPostingModel.last_seen_at.desc(), JobPostingModel.id)
                .all()
            )
            return [_stored_posting(row) for row in rows]
        finally:
            session.close()

    # --- Current matches -------------------------------------------------------

    def current(self, user_id: UUID, job_posting_id: UUID) -> CurrentMatch | None:
        """The candidate's current match for the posting, if there is one."""
        session = self.session_factory()
        try:
            row = (
                session.query(PostingMatchModel)
                .filter(
                    PostingMatchModel.user_id == user_id,
                    PostingMatchModel.job_posting_id == job_posting_id,
                    PostingMatchModel.current.is_(True),
                )
                .first()
            )
            return None if row is None else _current(row)
        finally:
            session.close()

    def current_matches(self, user_id: UUID) -> dict[UUID, CurrentMatch]:
        """Every current match of the candidate, by posting."""
        session = self.session_factory()
        try:
            rows = (
                session.query(PostingMatchModel)
                .filter(
                    PostingMatchModel.user_id == user_id,
                    PostingMatchModel.current.is_(True),
                )
                .all()
            )
            return {row.job_posting_id: _current(row) for row in rows}
        finally:
            session.close()

    def stored_match(
        self,
        user_id: UUID,
        job_posting_id: UUID,
        inputs: MatchInputs,
        content_hash: str | None,
    ) -> JobMatch | None:
        """The match stored under exactly these inputs and this content, if any."""
        session = self.session_factory()
        try:
            row = _row_for(session, user_id, job_posting_id, inputs)
            if (
                row is None
                or row.content_hash != content_hash
                or row.extractor_version != inputs.extractor_version
            ):
                return None
            return JobMatch.model_validate(row.match_json)
        finally:
            session.close()

    # --- Writes ----------------------------------------------------------------

    def stage(self, session: Session, outcome: MatchOutcome) -> PostingMatchModel | None:
        """Write one outcome in the caller's transaction. Does not commit.

        A match lands on the row its inputs key; an existing row takes the
        new score (the posting's content or extractor changed). That row
        becomes the candidate's current match for the posting, and any other
        stops being. An outcome without a match only retires the current one.
        """
        now = self.clock()
        current_filter = (
            PostingMatchModel.user_id == outcome.user_id,
            PostingMatchModel.job_posting_id == outcome.job_posting_id,
            PostingMatchModel.current.is_(True),
        )
        if outcome.match is None:
            session.query(PostingMatchModel).filter(*current_filter).update(
                {"current": False, "updated_at": now}, synchronize_session=False
            )
            return None

        match = outcome.match
        row = _row_for(session, outcome.user_id, outcome.job_posting_id, outcome.inputs)
        if row is None:
            row = PostingMatchModel(
                id=uuid4(),
                user_id=outcome.user_id,
                job_posting_id=outcome.job_posting_id,
                profile_version=outcome.inputs.profile_version,
                evidence_version=outcome.inputs.evidence_version,
                scorer_version=outcome.inputs.scorer_version,
                created_at=now,
            )
            session.add(row)
        closed_at = (
            session.query(JobPostingModel.closed_at)
            .filter(JobPostingModel.id == outcome.job_posting_id)
            .scalar()
        )
        row.content_hash = outcome.content_hash
        row.content_version = outcome.content_version
        row.extractor_version = outcome.inputs.extractor_version
        row.score = match.score
        row.weighted_score = match.weighted_score
        row.recommendation = match.recommendation.value
        row.components = dict(match.components)
        row.weights = dict(match.weights)
        row.matched_requirements = [
            item.model_dump(mode="json") for item in match.matched_requirements
        ]
        row.missing_requirements = [
            item.model_dump(mode="json") for item in match.missing_requirements
        ]
        row.similarity_evidence = [
            item.model_dump(mode="json") for item in match.similarity_evidence
        ]
        row.match_json = match.model_dump(mode="json")
        row.current = True
        row.closed_at = closed_at
        row.scored_at = now
        row.updated_at = now
        session.flush()
        session.query(PostingMatchModel).filter(
            *current_filter, PostingMatchModel.id != row.id
        ).update({"current": False, "updated_at": now}, synchronize_session=False)
        return row

    def write(self, outcomes: Iterable[MatchOutcome]) -> int:
        """Write outcomes outside any consumer: each in its own short transaction.

        One outcome losing a race on its key (a concurrent consumer wrote the
        same match) rolls back only itself. Returns how many were written.
        """
        written = 0
        for outcome in outcomes:
            session = self.session_factory()
            try:
                self.stage(session, outcome)
                session.commit()
                written += 1
                record_matches([outcome])
            except Exception:
                session.rollback()
                logger.warning(
                    "could not store the match of posting %s for user %s",
                    outcome.job_posting_id,
                    outcome.user_id,
                    exc_info=True,
                )
            finally:
                session.close()
        return written

    @staticmethod
    def stage_closed(session: Session, job_posting_id: UUID, closed_at: datetime) -> int:
        """Mark every open match of the posting closed. Does not commit."""
        return (
            session.query(PostingMatchModel)
            .filter(
                PostingMatchModel.job_posting_id == job_posting_id,
                PostingMatchModel.closed_at.is_(None),
            )
            .update({"closed_at": closed_at, "updated_at": closed_at}, synchronize_session=False)
        )

    def stage_reopened(self, session: Session, job_posting_id: UUID) -> int:
        """Mark every closed match of the posting open again. Does not commit."""
        return (
            session.query(PostingMatchModel)
            .filter(
                PostingMatchModel.job_posting_id == job_posting_id,
                PostingMatchModel.closed_at.isnot(None),
            )
            .update({"closed_at": None, "updated_at": self.clock()}, synchronize_session=False)
        )

    # --- The listing -------------------------------------------------------------

    def page(self, query: PostingMatchQuery, *, access: Access) -> PostingMatchPage:
        """The current matches `access` may see that `query` selects, best first."""
        owner = owner_of(access)
        session = self.session_factory()
        try:
            rows = session.query(PostingMatchModel, JobPostingModel).join(
                JobPostingModel, JobPostingModel.id == PostingMatchModel.job_posting_id
            )
            rows = rows.filter(PostingMatchModel.current.is_(True))
            if owner is not None:
                rows = rows.filter(PostingMatchModel.user_id == owner)
            if query.recommendations:
                rows = rows.filter(
                    PostingMatchModel.recommendation.in_(
                        [item.value for item in query.recommendations]
                    )
                )
            if query.board:
                rows = rows.filter(JobPostingModel.board == query.board)
            if query.company:
                rows = rows.filter(
                    func.lower(JobPostingModel.company) == query.company.strip().lower()
                )
            if query.since is not None:
                rows = rows.filter(PostingMatchModel.scored_at >= query.since)
            if query.state is MatchState.OPEN:
                rows = rows.filter(PostingMatchModel.closed_at.is_(None))
            elif query.state is MatchState.CLOSED:
                rows = rows.filter(PostingMatchModel.closed_at.isnot(None))

            total = rows.count()
            page = (
                rows.order_by(
                    PostingMatchModel.score.desc(),
                    PostingMatchModel.scored_at.desc(),
                    PostingMatchModel.id,
                )
                .offset(query.offset)
                .limit(query.limit)
                .all()
            )
            cited = _cited_evidence(session, [match for match, _ in page])
            matches = [_view(match, posting, cited) for match, posting in page]
            end = query.offset + len(matches)
            return PostingMatchPage(
                matches=matches,
                total=total,
                limit=query.limit,
                offset=query.offset,
                next_offset=end if end < total else None,
            )
        finally:
            session.close()

    # --- The digest --------------------------------------------------------------

    def digest(self, *, min_interval: timedelta = timedelta(0)) -> list[MatchDigest]:
        """Stage a `postings.matched` digest for each candidate with something new.

        New is: a current, open APPLY or MAYBE match on a posting no digest
        has listed for this candidate before -- so a posting re-scored under
        new evidence is not announced twice. A candidate whose last digest is
        younger than `min_interval` is skipped this time. The events and the
        marks commit together.
        """
        now = self.clock()
        wanted = [item.value for item in DIGEST_RECOMMENDATIONS]
        session = self.session_factory()
        try:
            listed = (
                select(PostingMatchModel.user_id, PostingMatchModel.job_posting_id)
                .where(PostingMatchModel.digested_at.isnot(None))
                .subquery()
            )
            pending = (
                session.query(PostingMatchModel, JobPostingModel)
                .join(JobPostingModel, JobPostingModel.id == PostingMatchModel.job_posting_id)
                .outerjoin(
                    listed,
                    (listed.c.user_id == PostingMatchModel.user_id)
                    & (listed.c.job_posting_id == PostingMatchModel.job_posting_id),
                )
                .filter(
                    PostingMatchModel.current.is_(True),
                    PostingMatchModel.closed_at.is_(None),
                    PostingMatchModel.digested_at.is_(None),
                    PostingMatchModel.recommendation.in_(wanted),
                    listed.c.user_id.is_(None),
                )
                .order_by(
                    PostingMatchModel.user_id,
                    PostingMatchModel.score.desc(),
                    PostingMatchModel.id,
                )
                .all()
            )
            by_user: dict[UUID, list[tuple[PostingMatchModel, JobPostingModel]]] = {}
            for match, posting in pending:
                by_user.setdefault(match.user_id, []).append((match, posting))

            digests: list[MatchDigest] = []
            for user_id, items in by_user.items():
                last = (
                    session.query(func.max(PostingMatchModel.digested_at))
                    .filter(PostingMatchModel.user_id == user_id)
                    .scalar()
                )
                if last is not None and now - last < min_interval:
                    continue
                entries = tuple(
                    DigestEntry(
                        match_id=match.id,
                        job_posting_id=posting.id,
                        title=posting.title,
                        company=posting.company,
                        recommendation=match.recommendation,
                        score=match.score,
                        scored_at=match.scored_at,
                    )
                    for match, posting in items
                )
                stage_event(
                    session,
                    EventEnvelope(
                        type=POSTINGS_MATCHED_EVENT,
                        source=MATCH_EVENT_SOURCE,
                        occurred_at=now,
                        subject_ref=f"user:{user_id}",
                        dedupe_key=f"{POSTINGS_MATCHED_EVENT}:{user_id}:{now.isoformat()}",
                        payload={
                            "user_id": str(user_id),
                            "since": last.isoformat() if last is not None else None,
                            "matches": [entry.model_dump(mode="json") for entry in entries],
                        },
                    ),
                )
                for match, _ in items:
                    match.digested_at = now
                digests.append(MatchDigest(user_id=user_id, since=last, entries=entries))
            session.commit()
            return digests
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()


class SqlPostingVectors:
    """Posting vectors in `job_posting_embeddings`, and evidence nearest one.

    What the similarity feature reads and writes. A posting's vector is kept
    per embedding model and version, with the `content_hash` of the text it
    was embedded from: a vector for other content is stale and is replaced
    in place, so the table keeps one row per (posting, model, version).
    """

    def __init__(self, session_factory: Callable[[], Session]):
        """Initialize with a callable returning a SQLAlchemy `Session`."""
        self.session_factory = session_factory

    def get(
        self, posting_key: str, *, model: str, version: str, content_hash: str
    ) -> list[float] | None:
        """The stored vector of this content of the posting, if there is one."""
        session = self.session_factory()
        try:
            row = (
                session.query(JobPostingEmbeddingModel)
                .join(
                    JobPostingModel, JobPostingModel.id == JobPostingEmbeddingModel.job_posting_id
                )
                .filter(
                    JobPostingModel.dedupe_key == posting_key,
                    JobPostingEmbeddingModel.embedding_model == model,
                    JobPostingEmbeddingModel.embedding_version == version,
                )
                .first()
            )
            if row is None or row.content_hash != content_hash:
                return None
            return list(row.embedding)
        finally:
            session.close()

    def put(
        self,
        posting_key: str,
        vector: Sequence[float],
        *,
        model: str,
        version: str,
        content_hash: str,
    ) -> bool:
        """Store the vector for the posting's content. False when the posting is not in the catalog."""
        session = self.session_factory()
        try:
            posting_id = (
                session.query(JobPostingModel.id)
                .filter(JobPostingModel.dedupe_key == posting_key)
                .scalar()
            )
            if posting_id is None:
                return False
            row = (
                session.query(JobPostingEmbeddingModel)
                .filter(
                    JobPostingEmbeddingModel.job_posting_id == posting_id,
                    JobPostingEmbeddingModel.embedding_model == model,
                    JobPostingEmbeddingModel.embedding_version == version,
                )
                .one_or_none()
            )
            if row is None:
                row = JobPostingEmbeddingModel(
                    job_posting_id=posting_id, embedding_model=model, embedding_version=version
                )
                session.add(row)
            row.embedding = list(vector)
            row.content_hash = content_hash
            session.commit()
            return True
        except IntegrityError:
            # Another consumer stored the same posting's vector first; theirs serves.
            session.rollback()
            return False
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    def has_evidence(self, user_id: UUID, *, model: str) -> bool:
        """Whether the user has any active chunk embedded by `model`."""
        session = self.session_factory()
        try:
            return (
                session.query(EvidenceChunkModel.id)
                .filter(
                    EvidenceChunkModel.user_id == user_id,
                    EvidenceChunkModel.embedding_model == model,
                    EvidenceChunkModel.retired_at.is_(None),
                )
                .first()
                is not None
            )
        finally:
            session.close()

    def nearest_evidence(
        self, user_id: UUID, vector: Sequence[float], *, model: str, top_k: int
    ) -> list[tuple[str, str, float]]:
        """The user's active chunks under `model` nearest `vector`: `(id, source_type, cosine)`.

        pgvector's cosine distance on Postgres; ranked in Python elsewhere
        (`EvidenceChunkRepository.find_similar`).
        """
        session = self.session_factory()
        try:
            rows = EvidenceChunkRepository(session).find_similar(
                query_embedding=list(vector),
                embedding_model=model,
                user_id=user_id,
                top_k=top_k,
            )
            return [
                (str(chunk.id), chunk.source_type, float(similarity))
                for chunk, similarity in rows
                if (chunk.chunk_text or "").strip()
            ]
        finally:
            session.close()


# --- Helpers ------------------------------------------------------------------------


def _evidence_version(session: Session, user_id: UUID) -> str:
    rows = session.query(
        EvidenceChunkModel.id,
        EvidenceChunkModel.embedding_model,
        EvidenceChunkModel.embedding_version,
    ).filter(
        EvidenceChunkModel.user_id == user_id,
        EvidenceChunkModel.retired_at.is_(None),
    )
    return evidence_version((str(chunk_id), model, version) for chunk_id, model, version in rows)


def _stored_posting(row: JobPostingModel) -> StoredPosting:
    return StoredPosting(
        job_posting_id=row.id,
        source=row.source,
        raw=dict(row.raw_json) if isinstance(row.raw_json, dict) else {},
        content_hash=row.content_hash,
        content_version=row.content_version or 1,
        closed_at=row.closed_at,
    )


def _current(row: PostingMatchModel) -> CurrentMatch:
    return CurrentMatch(
        match_id=row.id,
        job_posting_id=row.job_posting_id,
        inputs=MatchInputs(
            profile_version=row.profile_version,
            evidence_version=row.evidence_version,
            scorer_version=row.scorer_version,
            extractor_version=row.extractor_version,
        ),
        content_hash=row.content_hash,
        closed=row.closed_at is not None,
    )


def _row_for(
    session: Session, user_id: UUID, job_posting_id: UUID, inputs: MatchInputs
) -> PostingMatchModel | None:
    return (
        session.query(PostingMatchModel)
        .filter(
            PostingMatchModel.user_id == user_id,
            PostingMatchModel.job_posting_id == job_posting_id,
            PostingMatchModel.profile_version == inputs.profile_version,
            PostingMatchModel.evidence_version == inputs.evidence_version,
            PostingMatchModel.scorer_version == inputs.scorer_version,
        )
        .one_or_none()
    )


def _cited_ids(row: PostingMatchModel) -> list[str]:
    ids = [item.get("evidence_id") for item in row.matched_requirements or []]
    ids += [item.get("evidence_id") for item in row.similarity_evidence or []]
    ids += [
        cover.get("evidence_id")
        for project in (row.match_json or {}).get("aligned_projects") or []
        for cover in project.get("covers") or []
    ]
    return [str(item) for item in ids if item]


def _as_uuid(value: str) -> UUID | None:
    try:
        return UUID(value)
    except (TypeError, ValueError):
        return None


def _cited_evidence(
    session: Session, rows: Sequence[PostingMatchModel]
) -> dict[tuple[UUID, str], CitedEvidence]:
    """The chunks the rows cite, keyed by (owner, evidence id).

    Looked up with each row's own owner: a citation resolves only to a chunk
    of the candidate the match belongs to.
    """
    wanted: dict[UUID, set[UUID]] = {}
    for row in rows:
        for evidence_id in _cited_ids(row):
            parsed = _as_uuid(evidence_id)
            if parsed is not None:
                wanted.setdefault(row.user_id, set()).add(parsed)
    found: dict[tuple[UUID, str], CitedEvidence] = {}
    for user_id, ids in wanted.items():
        chunks = (
            session.query(EvidenceChunkModel)
            .filter(EvidenceChunkModel.user_id == user_id, EvidenceChunkModel.id.in_(list(ids)))
            .all()
        )
        for chunk in chunks:
            text = " ".join((chunk.chunk_text or "").split())
            if len(text) > EVIDENCE_EXCERPT_CHARS:
                text = text[: EVIDENCE_EXCERPT_CHARS - 1].rstrip() + "…"
            found[(user_id, str(chunk.id))] = CitedEvidence(
                evidence_id=str(chunk.id),
                source_type=chunk.source_type,
                source_ref=chunk.source_ref,
                excerpt=text,
                retired=chunk.retired_at is not None,
            )
    return found


def _view(
    row: PostingMatchModel,
    posting: JobPostingModel,
    cited: dict[tuple[UUID, str], CitedEvidence],
) -> PostingMatch:
    match = JobMatch.model_validate(row.match_json)
    evidence = []
    seen: set[str] = set()
    for evidence_id in _cited_ids(row):
        item = cited.get((row.user_id, evidence_id))
        if item is not None and evidence_id not in seen:
            seen.add(evidence_id)
            evidence.append(item)
    return PostingMatch(
        match_id=row.id,
        job_posting_id=posting.id,
        title=posting.title,
        company=posting.company,
        source=posting.source,
        board=posting.board,
        location=posting.location,
        url=posting.url,
        score=row.score,
        recommendation=match.recommendation,
        components=dict(row.components or {}),
        weights=dict(row.weights or {}),
        matched_requirements=match.matched_requirements,
        missing_requirements=match.missing_requirements,
        similarity_evidence=match.similarity_evidence,
        aligned_projects=match.aligned_projects,
        risks=match.risks,
        reasons=match.reasons,
        evidence=tuple(evidence),
        state=MatchState.CLOSED if row.closed_at is not None else MatchState.OPEN,
        profile_version=row.profile_version,
        evidence_version=row.evidence_version,
        scorer_version=row.scorer_version,
        content_version=row.content_version or 1,
        scored_at=row.scored_at,
        closed_at=row.closed_at,
    )


def record_matches(outcomes: Iterable[MatchOutcome]) -> None:
    """Count stored matches by recommendation. Call once they are committed.

    A retirement (`match is None`) is not a match and is not counted. The
    recommendation is the only label: never the posting, the candidate or
    anything either says.
    """
    for outcome in outcomes:
        if outcome.match is not None:
            metrics.add(Metric.DISCOVERY_MATCHES, recommendation=outcome.match.recommendation)


__all__ = [
    "CurrentMatch",
    "MatchDigest",
    "MatchOutcome",
    "SqlPostingMatchStore",
    "SqlPostingVectors",
    "StoredPosting",
    "record_matches",
]
