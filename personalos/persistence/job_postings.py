"""The durable catalog of discovered job postings, and their lifecycle.

**Identity.** A posting is `(provider, board, source_job_id)`
(`NormalizedPosting.posting_key`, stored in `job_postings.dedupe_key` and
unique there), so the second run of a search, a crawl replayed after a crash,
or an employer fixing a typo all land on the row the first sighting created
-- via the unique constraint, not via a read-then-write two workers could
both win. A content change updates the row in place and bumps its
`content_version`. The same role on two boards is two rows sharing a
`cross_post_key`: linked (`cross_posts`), never merged.

**Lifecycle.** The background crawl (`apps.worker.discovery`) writes what is
new or changed through `observe`, then `reconcile`s the whole listing: every
posting listed gets `last_seen_at` (and is reopened if it was closed); every
open posting of the board a successful, complete listing left out gets one
more `missed_crawls`, and is closed at `CLOSE_AFTER_MISSED_CRAWLS`. A failed
crawl never reaches `reconcile`, so it closes nothing.

**Events.** Each of those changes stages its outbox event --
`posting.discovered`, `posting.changed`, `posting.closed`,
`posting.reopened` -- through `stage_event`, in the transaction that writes
the row, keyed so a replay stages nothing twice.

A Job Search run reads the catalog back through `SqlPostingStore` rather than
calling the boards.
"""

import asyncio
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from uuid import UUID

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from personalos.domain.discovery import (
    CLOSE_AFTER_MISSED_CRAWLS,
    DEFAULT_POSTING_WINDOW_DAYS,
    BoardListing,
    KnownPostings,
    PostingEventType,
    SeenPosting,
    matches_profile,
)
from personalos.domain.events import EventEnvelope
from personalos.domain.job_search import (
    NormalizedPosting,
    PersistedPosting,
    RawPosting,
    SearchProfile,
)
from personalos.persistence.event_outbox import stage_event
from personalos.persistence.models import JobBoardModel, JobPostingModel

logger = logging.getLogger(__name__)

#: `EventEnvelope.source` of the events the catalog stages.
EVENT_SOURCE = "job_catalog"


@dataclass(frozen=True)
class Reconciliation:
    """What one crawl's listing did to its board's stored postings."""

    seen: int = 0
    missed: int = 0
    closed: tuple[UUID, ...] = ()
    reopened: tuple[UUID, ...] = ()
    #: Listed ids with no stored row: the crawl believed it knew them, but
    #: the row is gone (purged) or was never written. Dropped from the
    #: seen-set so the next crawl fetches them again.
    unknown: tuple[str, ...] = field(default_factory=tuple)


class SqlPostingCatalog:
    """Binds the graph's `PostingCatalog` port, and the crawl's writer, to `job_postings`.

    Takes a session factory rather than a session, as `PendingCheckpointStore`
    does: each posting is its own short transaction, so one losing an insert
    race rolls back only itself.
    """

    def __init__(
        self,
        session_factory: Callable[[], Session],
        *,
        clock: Callable[[], datetime] = datetime.utcnow,
        close_after: int = CLOSE_AFTER_MISSED_CRAWLS,
    ):
        """Initialize with a callable returning a SQLAlchemy `Session`."""
        if close_after < 1:
            raise ValueError("close_after must be at least 1")
        self.session_factory = session_factory
        self.clock = clock
        self.close_after = close_after

    # --- Writing postings -----------------------------------------------------

    async def record(self, postings: Sequence[NormalizedPosting]) -> list[PersistedPosting]:
        """Store each posting once, returning the row every one resolved to.

        A posting already stored keeps its row; if its content differs, the
        row takes the new content and its next content version. Its
        `last_seen_at` is left alone -- a run that read it back from the
        catalog did not see it listed.
        """
        session = self.session_factory()
        try:
            return [self._record_one(session, posting) for posting in postings]
        finally:
            session.close()

    async def observe(
        self, postings: Sequence[NormalizedPosting], *, seen_at: datetime
    ) -> list[PersistedPosting]:
        """Store each posting a crawl listed, once, and mark it seen at `seen_at`.

        Idempotent: the same listing written twice -- a crawl replayed after
        a crash -- lands on the same rows, at the same content version.
        `last_seen_at` only moves forward. A closed posting observed again is
        reopened. Run off the event loop: a crawl may write hundreds of rows,
        and the worker's loop is also running workflows and other crawls.
        """
        return await asyncio.to_thread(self._observe, list(postings), seen_at)

    def _observe(
        self, postings: Sequence[NormalizedPosting], seen_at: datetime
    ) -> list[PersistedPosting]:
        session = self.session_factory()
        try:
            return [self._record_one(session, posting, seen_at=seen_at) for posting in postings]
        finally:
            session.close()

    def _record_one(
        self, session: Session, posting: NormalizedPosting, *, seen_at: datetime | None = None
    ) -> PersistedPosting:
        key = posting.posting_key
        existing = self._row_for_key(session, key)
        if existing is None:
            row = _to_row(posting)
            row.last_seen_at = seen_at or self.clock()
            session.add(row)
            try:
                session.flush()
                _stage(session, PostingEventType.DISCOVERED, row, row.last_seen_at)
                session.commit()
            except IntegrityError:
                # Lost the insert race on the key; the winner's row is the one
                # this posting resolves to (and the winner staged the event).
                session.rollback()
                existing = self._row_for_key(session, key)
                if existing is None:  # pragma: no cover - a unique violation implies a row
                    raise
            else:
                return PersistedPosting(
                    job_posting_id=row.id, dedupe_key=key, created=True, content_version=1
                )

        now = self.clock()
        changed = reopened = False
        content_hash = posting.content_hash
        if existing.content_hash != content_hash:
            # A row stored before content versions has no hash: it takes this
            # one without counting as a change, since nothing says it differs.
            changed = existing.content_hash is not None
            _apply_content(existing, posting)
            if changed:
                existing.content_version = (existing.content_version or 1) + 1
                _stage(session, PostingEventType.CHANGED, existing, seen_at or now)
            existing.updated_at = now
        if seen_at is not None:
            if existing.last_seen_at is None or existing.last_seen_at < seen_at:
                existing.last_seen_at = seen_at
            existing.missed_crawls = 0
            if existing.closed_at is not None:
                existing.closed_at = None
                reopened = True
                _stage(session, PostingEventType.REOPENED, existing, seen_at)
        session.commit()
        return PersistedPosting(
            job_posting_id=existing.id,
            dedupe_key=key,
            created=False,
            changed=changed,
            content_version=existing.content_version or 1,
            reopened=reopened,
        )

    @staticmethod
    def _row_for_key(session: Session, key: str) -> JobPostingModel | None:
        return session.query(JobPostingModel).filter(JobPostingModel.dedupe_key == key).first()

    # --- The crawl's lifecycle ------------------------------------------------

    async def reconcile(
        self, source: str, board: str, listing: BoardListing, *, seen_at: datetime
    ) -> Reconciliation:
        """Apply one *successful* crawl's listing to the board's stored postings.

        - Listed: `last_seen_at` moves to `seen_at`, `missed_crawls` resets,
          `source_version` takes the listed version, and a closed posting is
          reopened (`posting.reopened`).
        - Not listed, by a complete listing (or `gone`, by an incomplete one):
          one more `missed_crawls`; at `close_after` it is closed
          (`posting.closed`).
        - `not_modified` (the board answered `304`): the board is as it was,
          so whatever was listed last time is listed again and whatever was
          missing is missing again.

        Never call this for a failed crawl: a board that could not be read
        says nothing about what it lists.
        """
        return await asyncio.to_thread(self._reconcile, source, board, listing, seen_at)

    def _reconcile(
        self, source: str, board: str, listing: BoardListing, seen_at: datetime
    ) -> Reconciliation:
        session = self.session_factory()
        try:
            rows = (
                session.query(JobPostingModel)
                .filter(
                    JobPostingModel.source == source,
                    JobPostingModel.board == board,
                    JobPostingModel.source_job_id.isnot(None),
                )
                .all()
            )
            tally = _Tally(session, seen_at, self.close_after)
            if listing.not_modified:
                # Unchanged since the last crawl: listed then is listed now,
                # and missing then is missing again.
                for row in (row for row in rows if row.closed_at is None):
                    if row.missed_crawls:
                        tally.miss(row)
                    else:
                        tally.touch(row)
            else:
                by_id = {row.source_job_id: row for row in rows}
                listed = listing.listed_versions()
                for source_job_id, version in listed.items():
                    row = by_id.get(source_job_id)
                    if row is None:
                        tally.unknown.append(source_job_id)
                        continue
                    tally.touch(row)
                    if version is not None:
                        row.source_version = version[:255]
                for row in _absent(listing, by_id, listed):
                    tally.miss(row)
            session.commit()
            return tally.result()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    async def known(self, source: str, board: str) -> KnownPostings:
        """The board's seen-set as Postgres mirrors it: what a crawl starts from without Redis.

        Every open posting of the board, with its `source_version` and
        `content_hash`, and the board's validators. A closed posting is not
        in it: listed again, it is fetched, written and reopened.
        """
        return await asyncio.to_thread(self._known, source, board)

    def _known(self, source: str, board: str) -> KnownPostings:
        session = self.session_factory()
        try:
            seen = {
                source_job_id: SeenPosting(version=version, content_hash=content_hash)
                for source_job_id, version, content_hash in session.query(
                    JobPostingModel.source_job_id,
                    JobPostingModel.source_version,
                    JobPostingModel.content_hash,
                ).filter(
                    JobPostingModel.source == source,
                    JobPostingModel.board == board,
                    JobPostingModel.source_job_id.isnot(None),
                    JobPostingModel.closed_at.is_(None),
                )
            }
            validators = (
                session.query(JobBoardModel.etag, JobBoardModel.last_modified)
                .filter(JobBoardModel.provider == source, JobBoardModel.token == board)
                .first()
            )
            etag, last_modified = validators if validators else (None, None)
            return KnownPostings(etag=etag, last_modified=last_modified, seen=seen)
        finally:
            session.close()

    # --- Cross-posts ----------------------------------------------------------

    def cross_posts(self, job_posting_id: UUID) -> list[UUID]:
        """Other postings that are probably the same role: same `cross_post_key`, open first."""
        session = self.session_factory()
        try:
            key = (
                session.query(JobPostingModel.cross_post_key)
                .filter(JobPostingModel.id == job_posting_id)
                .scalar()
            )
            if key is None:
                return []
            rows = (
                session.query(JobPostingModel.id, JobPostingModel.closed_at)
                .filter(
                    JobPostingModel.cross_post_key == key,
                    JobPostingModel.id != job_posting_id,
                )
                .all()
            )
            return [row_id for row_id, closed_at in sorted(rows, key=lambda r: r[1] is not None)]
        finally:
            session.close()


class _Tally:
    """One reconcile's changes to rows, and the events they stage."""

    def __init__(self, session: Session, seen_at: datetime, close_after: int):
        self.session = session
        self.seen_at = seen_at
        self.close_after = close_after
        self.seen = 0
        self.missed = 0
        self.closed: list[UUID] = []
        self.reopened: list[UUID] = []
        self.unknown: list[str] = []

    def touch(self, row: JobPostingModel) -> None:
        """Listed: seen now, its missed count reset, reopened if it was closed."""
        self.seen += 1
        if row.last_seen_at is None or row.last_seen_at < self.seen_at:
            row.last_seen_at = self.seen_at
        row.missed_crawls = 0
        if row.closed_at is not None:
            row.closed_at = None
            _stage(self.session, PostingEventType.REOPENED, row, self.seen_at)
            self.reopened.append(row.id)

    def miss(self, row: JobPostingModel) -> None:
        """Missing from a successful crawl: one more miss, closed at `close_after`."""
        self.missed += 1
        row.missed_crawls = (row.missed_crawls or 0) + 1
        if row.closed_at is None and row.missed_crawls >= self.close_after:
            row.closed_at = self.seen_at
            _stage(self.session, PostingEventType.CLOSED, row, self.seen_at)
            self.closed.append(row.id)

    def result(self) -> Reconciliation:
        return Reconciliation(
            seen=self.seen,
            missed=self.missed,
            closed=tuple(self.closed),
            reopened=tuple(self.reopened),
            unknown=tuple(self.unknown),
        )


def _absent(
    listing: BoardListing, by_id: dict[str, JobPostingModel], listed: dict[str, str | None]
) -> list[JobPostingModel]:
    """The open postings this listing shows to be missing.

    A complete listing: every open posting it did not list. An incomplete one
    (capped searches): only those re-checked and found `gone`.
    """
    if listing.complete:
        candidates = [row for source_job_id, row in by_id.items() if source_job_id not in listed]
    else:
        candidates = [by_id[key] for key in dict.fromkeys(listing.gone) if key in by_id]
    return [row for row in candidates if row.closed_at is None]


def _stage(
    session: Session, event: PostingEventType, row: JobPostingModel, occurred_at: datetime
) -> None:
    """Stage `event` about `row` in the caller's transaction.

    Keyed by the fact: a posting is discovered once, changes once per content
    version, and closes or reopens once per moment it does.
    """
    fact = {
        PostingEventType.DISCOVERED: "",
        PostingEventType.CHANGED: f":v{row.content_version}",
        PostingEventType.CLOSED: f":{occurred_at.isoformat()}",
        PostingEventType.REOPENED: f":{occurred_at.isoformat()}",
    }[event]
    stage_event(
        session,
        EventEnvelope(
            type=event.value,
            source=EVENT_SOURCE,
            occurred_at=occurred_at,
            subject_ref=f"job_posting:{row.id}",
            dedupe_key=f"{event.value}:{row.id}{fact}",
            payload={
                "job_posting_id": str(row.id),
                "source": row.source,
                "board": row.board,
                "source_job_id": row.source_job_id,
                "company": row.company,
                "title": row.title,
                "content_version": row.content_version or 1,
                "cross_post_key": row.cross_post_key,
            },
        ),
    )


def _apply_content(row: JobPostingModel, posting: NormalizedPosting) -> None:
    """Write a posting's content onto its existing row; its identity and history stay."""
    fresh = _to_row(posting)
    for column in (
        "title",
        "company",
        "location",
        "url",
        "raw_json",
        "normalized_json",
        "description_hash",
        "posted_at",
        "content_hash",
        "cross_post_key",
    ):
        setattr(row, column, getattr(fresh, column))
    if row.board is None:
        row.board = fresh.board


def _to_row(posting: NormalizedPosting) -> JobPostingModel:
    """Flatten a posting into its row, clipped to the column widths.

    Clipped rather than rejected: the text is whatever a provider sent, and an
    over-long title should cost its tail, not the posting.
    """
    return JobPostingModel(
        source=posting.source[:100],
        source_job_id=posting.source_job_id[:255] if posting.source_job_id else None,
        board=posting.board[:255] if posting.board else None,
        title=posting.title[:500],
        company=posting.company[:255],
        location=posting.location[:255] if posting.location else None,
        url=posting.url,
        raw_json=posting.raw,
        normalized_json=posting.model_dump(mode="json", exclude={"raw"}),
        description_hash=posting.description_hash,
        dedupe_key=posting.posting_key,
        content_hash=posting.content_hash,
        content_version=1,
        cross_post_key=posting.cross_post_key,
        missed_crawls=0,
        posted_at=posting.posted_at,
    )


class SqlPostingStore:
    """Binds the graph's `PostingSource` port: recently listed postings that fit a profile.

    What a Job Search run reads instead of calling the boards. A posting is a
    candidate when it is open, a crawl listed it within the last
    `window_days`, and it passes the profile's recall filter
    (`personalos.domain.discovery.matches_profile`, the filter the adapters
    apply to a live search). Newest-seen first, at most `limit`.

    Rows are read in batches and filtered here, since the filter folds and
    alias-matches text in ways SQL does not; the window keeps the scan to
    postings that are still listed.
    """

    #: Rows fetched per round trip while filtering.
    BATCH_SIZE = 500

    def __init__(
        self,
        session_factory: Callable[[], Session],
        *,
        window_days: int = DEFAULT_POSTING_WINDOW_DAYS,
        clock: Callable[[], datetime] = datetime.utcnow,
    ):
        if window_days < 1:
            raise ValueError("window_days must be at least 1")
        self.session_factory = session_factory
        self.window = timedelta(days=window_days)
        self.clock = clock

    async def recent(self, profile: SearchProfile, *, limit: int) -> list[RawPosting]:
        """Up to `limit` postings seen within the window that match `profile`."""
        since = self.clock() - self.window
        found: list[RawPosting] = []
        session = self.session_factory()
        try:
            query = (
                session.query(JobPostingModel.source, JobPostingModel.raw_json)
                .filter(
                    JobPostingModel.last_seen_at >= since,
                    JobPostingModel.closed_at.is_(None),
                )
                .order_by(JobPostingModel.last_seen_at.desc(), JobPostingModel.id)
            )
            offset = 0
            while len(found) < limit:
                rows = query.offset(offset).limit(self.BATCH_SIZE).all()
                if not rows:
                    break
                offset += len(rows)
                for source, raw in rows:
                    payload = raw if isinstance(raw, dict) else {}
                    if payload and matches_profile(payload, profile):
                        found.append(RawPosting(provider=source, payload=dict(payload)))
                        if len(found) >= limit:
                            break
            return found
        finally:
            session.close()


__all__ = ["EVENT_SOURCE", "Reconciliation", "SqlPostingCatalog", "SqlPostingStore"]
