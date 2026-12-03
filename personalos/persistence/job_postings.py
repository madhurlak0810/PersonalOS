"""The durable catalog of discovered job postings.

Where cross-provider and cross-run dedupe is actually settled. The graph's
`deduplicate` node collapses duplicates *within* one run; this is what makes
the second run of the same search, or a second provider on a later day, land
on the row the first one created -- via the unique constraint on
`job_postings.dedupe_key`, not via a read-then-write that two workers could
both win.

The background crawl (`apps.worker.discovery`) writes through `observe`,
which also stamps `last_seen_at`: a crawl replayed after a crash lands on the
same rows, so it duplicates nothing. A Job Search run reads the catalog back
through `SqlPostingStore` rather than calling the boards.
"""

import asyncio
import logging
from collections.abc import Callable, Sequence
from datetime import datetime, timedelta

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from personalos.domain.discovery import DEFAULT_POSTING_WINDOW_DAYS, matches_profile
from personalos.domain.job_search import (
    NormalizedPosting,
    PersistedPosting,
    RawPosting,
    SearchProfile,
)
from personalos.persistence.models import JobPostingModel

logger = logging.getLogger(__name__)


class SqlPostingCatalog:
    """Binds the graph's `PostingCatalog` port to the `job_postings` table.

    Takes a session factory rather than a session, as `PendingCheckpointStore`
    does: each posting is its own short transaction, so one losing an insert
    race rolls back only itself.
    """

    def __init__(
        self,
        session_factory: Callable[[], Session],
        *,
        clock: Callable[[], datetime] = datetime.utcnow,
    ):
        """Initialize with a callable returning a SQLAlchemy `Session`."""
        self.session_factory = session_factory
        self.clock = clock

    async def record(self, postings: Sequence[NormalizedPosting]) -> list[PersistedPosting]:
        """Store each posting once, returning the row every one resolved to.

        The existing row wins whole: a posting seen again is not re-attributed
        to whichever provider returned it most recently, and its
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
        a crash -- lands on the same rows. `last_seen_at` only moves forward.
        Run off the event loop: a crawl writes hundreds of rows, and the
        worker's loop is also running workflows and other crawls.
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
        key = posting.dedupe_key
        existing = self._row_for_key(session, key)
        if existing is None:
            row = _to_row(posting)
            row.last_seen_at = seen_at or self.clock()
            session.add(row)
            try:
                session.commit()
            except IntegrityError:
                # Lost the insert race on `dedupe_key`; the winner's row is the
                # one this posting resolves to.
                session.rollback()
                existing = self._row_for_key(session, key)
                if existing is None:  # pragma: no cover - a unique violation implies a row
                    raise
            else:
                return PersistedPosting(job_posting_id=row.id, dedupe_key=key, created=True)
        if seen_at is not None and (
            existing.last_seen_at is None or existing.last_seen_at < seen_at
        ):
            existing.last_seen_at = seen_at
            session.commit()
        return PersistedPosting(job_posting_id=existing.id, dedupe_key=key, created=False)

    @staticmethod
    def _row_for_key(session: Session, dedupe_key: str) -> JobPostingModel | None:
        return (
            session.query(JobPostingModel).filter(JobPostingModel.dedupe_key == dedupe_key).first()
        )


def _to_row(posting: NormalizedPosting) -> JobPostingModel:
    """Flatten a posting into its row, clipped to the column widths.

    Clipped rather than rejected: the text is whatever a provider sent, and an
    over-long title should cost its tail, not the posting.
    """
    return JobPostingModel(
        source=posting.source[:100],
        source_job_id=posting.source_job_id[:255] if posting.source_job_id else None,
        title=posting.title[:500],
        company=posting.company[:255],
        location=posting.location[:255] if posting.location else None,
        url=posting.url,
        raw_json=posting.raw,
        normalized_json=posting.model_dump(mode="json", exclude={"raw"}),
        description_hash=posting.description_hash,
        dedupe_key=posting.dedupe_key,
        posted_at=posting.posted_at,
    )


class SqlPostingStore:
    """Binds the graph's `PostingSource` port: recently listed postings that fit a profile.

    What a Job Search run reads instead of calling the boards. A posting is a
    candidate when a crawl listed it within the last `window_days` and it
    passes the profile's recall filter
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
                .filter(JobPostingModel.last_seen_at >= since)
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


__all__ = ["SqlPostingCatalog", "SqlPostingStore"]
