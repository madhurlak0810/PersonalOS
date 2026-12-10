"""`job_boards`: the registry of watched job boards, and how each last answered.

Boards are install-wide, but changing one is scoped like everything else an
actor touches: an `ActorScope` may enable, disable or remove only the boards
it added, and a caller allowed to manage every board (an `admin` token, or
the CLI acting for the install) says so with `include_unowned=True`. A board
someone else added is `NotFound` to the rest, the same as one that does not
exist. Listing is open to every caller: a board is a public URL and an
employer name, nothing of anyone's.

This module stores; it decides nothing about whether a token is real. The
registry (`personalos.executor.job_boards.JobBoardRegistry`) probes the
provider before calling `create`.

The background crawl (`apps.worker.discovery`) claims a board here before it
reads it (`claim_crawl`) and writes the result here after
(`finish_crawl`). The claim is a guarded UPDATE, so whatever the crawl's
queue and locks do -- Redis or in-process, one worker or many -- Postgres
alone decides that a board is read at most once at a time and never before
it is due.
"""

import logging
from collections.abc import Callable, Iterable
from datetime import datetime, timedelta

from sqlalchemy import func
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from personalos.domain.board_health import (
    DEFAULT_EMPTY_BOARD_MIN_POSTINGS,
    DEFAULT_FAILING_AFTER_SECONDS,
    EMPTY_BOARD_LOOKBACK,
    DiscoveryHealth,
    assess_discovery,
)
from personalos.domain.discovery import DEFAULT_SCHEDULE, CrawlSchedule, next_crawl_at
from personalos.domain.errors import Conflict, NotFound, ValidationFailed
from personalos.domain.job_boards import (
    DEFAULT_CRAWL_INTERVAL_SECONDS,
    SEED_ACTOR,
    BoardProvider,
    BoardSeed,
    CrawlStatus,
    JobBoard,
    SeedReport,
    requires_terms_acknowledgement,
    robots_url,
)
from personalos.domain.ownership import Access, ActorScope, owner_of
from personalos.persistence.models import JobBoardModel, JobPostingModel

logger = logging.getLogger(__name__)


class SqlJobBoardStore:
    """Reads and writes `job_boards`."""

    def __init__(
        self,
        session_factory: Callable[[], Session],
        *,
        clock: Callable[[], datetime] = datetime.utcnow,
    ):
        """Take the session factory; `clock` stamps every write."""
        self.session_factory = session_factory
        self.clock = clock

    # --- Reads ---------------------------------------------------------------

    def boards(
        self, *, provider: BoardProvider | None = None, enabled_only: bool = False
    ) -> list[JobBoard]:
        """Every board, by provider then token."""
        session = self.session_factory()
        try:
            query = session.query(JobBoardModel)
            if provider is not None:
                query = query.filter(JobBoardModel.provider == BoardProvider(provider).value)
            if enabled_only:
                query = query.filter(JobBoardModel.enabled.is_(True))
            rows = query.order_by(JobBoardModel.provider, JobBoardModel.token).all()
            return [_board(row) for row in rows]
        finally:
            session.close()

    def get(self, board_id: int) -> JobBoard | None:
        """One board by id."""
        session = self.session_factory()
        try:
            row = session.get(JobBoardModel, board_id)
            return _board(row) if row is not None else None
        finally:
            session.close()

    def find(self, provider: BoardProvider, token: str) -> JobBoard | None:
        """One board by its natural key (the token in stored form)."""
        session = self.session_factory()
        try:
            row = _by_key(session, provider, token)
            return _board(row) if row is not None else None
        finally:
            session.close()

    def health(
        self,
        *,
        now: datetime | None = None,
        schedule: CrawlSchedule = DEFAULT_SCHEDULE,
        failing_after_seconds: float = DEFAULT_FAILING_AFTER_SECONDS,
        empty_min_postings: int = DEFAULT_EMPTY_BOARD_MIN_POSTINGS,
    ) -> DiscoveryHealth:
        """Every enabled board's health and the crawl lag (`personalos.domain.board_health`).

        For a board whose last crawl answered with no postings, how many it
        listed in the lookback window is read from `job_postings`, so a
        sudden drop to zero can be told from a board that was always empty.
        """
        now = now or self.clock()
        boards = self.boards(enabled_only=True)
        empty = [
            board
            for board in boards
            if board.last_status is CrawlStatus.OK and board.posting_count == 0
        ]
        recent: dict[int, int] = {}
        if empty:
            session = self.session_factory()
            try:
                since = now - EMPTY_BOARD_LOOKBACK
                for board in empty:
                    recent[board.id] = (
                        session.query(func.count(JobPostingModel.id))
                        .filter(
                            JobPostingModel.source == board.provider.value,
                            JobPostingModel.board == board.token,
                            JobPostingModel.last_seen_at >= since,
                        )
                        .scalar()
                        or 0
                    )
            finally:
                session.close()
        return assess_discovery(
            boards,
            now,
            schedule=schedule,
            failing_after_seconds=failing_after_seconds,
            recent_postings=recent,
            empty_min_postings=empty_min_postings,
        )

    # --- Writes --------------------------------------------------------------

    def revalidated(
        self,
        board_id: int,
        *,
        found: bool,
        posting_count: int | None,
        access: Access,
        include_unowned: bool = False,
    ) -> JobBoard:
        """Record a fresh probe of a board the caller may manage.

        Found: the board answers again. Its failures are cleared and its list
        validators dropped, so it is due on its plain interval after its last
        crawl (straight away, for one that has been failing a while) and that
        crawl lists everything afresh. Not found: it is marked so, and stays
        down until it is removed or found again.
        """
        session = self.session_factory()
        try:
            row = _managed(session, board_id, access, include_unowned)
            if found:
                row.last_status = CrawlStatus.OK.value
                row.consecutive_failures = 0
                if posting_count is not None:
                    row.posting_count = posting_count
                row.etag = None
                row.last_modified = None
            else:
                row.last_status = CrawlStatus.NOT_FOUND.value
                row.consecutive_failures = max(row.consecutive_failures or 0, 1)
            row.updated_at = self.clock()
            session.commit()
            return _board(row)
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    def create(
        self,
        *,
        provider: BoardProvider,
        token: str,
        company: str,
        added_by: str,
        enabled: bool = True,
        crawl_interval_seconds: int = DEFAULT_CRAWL_INTERVAL_SECONDS,
        posting_count: int | None = None,
        terms_acknowledged: bool = False,
    ) -> JobBoard:
        """Store a board. `Conflict` if `(provider, token)` is already registered.

        A Workday board with `enabled` needs `terms_acknowledged`; the
        acknowledgement is recorded as `added_by`, now.
        """
        provider = BoardProvider(provider)
        if enabled and requires_terms_acknowledgement(provider) and not terms_acknowledged:
            raise ValidationFailed(_acknowledgement_message(provider, token))
        now = self.clock()
        row = JobBoardModel(
            provider=provider.value,
            token=token,
            company=company,
            enabled=enabled,
            crawl_interval_seconds=crawl_interval_seconds,
            posting_count=posting_count,
            consecutive_failures=0,
            added_by=added_by,
            terms_acknowledged_by=added_by if terms_acknowledged else None,
            terms_acknowledged_at=now if terms_acknowledged else None,
            created_at=now,
            updated_at=now,
        )
        session = self.session_factory()
        try:
            session.add(row)
            session.commit()
            return _board(row)
        except IntegrityError as exc:
            session.rollback()
            raise Conflict(f"{provider.value} board '{token}' is already registered") from exc
        finally:
            session.close()

    def set_enabled(
        self,
        board_id: int,
        enabled: bool,
        *,
        access: Access,
        include_unowned: bool = False,
        acknowledge_terms: bool = False,
    ) -> JobBoard:
        """Enable or disable a board the caller may manage.

        Enabling a Workday board that has no acknowledgement needs
        `acknowledge_terms`, which records the caller and the time. An
        acknowledgement already on the row stands.
        """
        session = self.session_factory()
        try:
            row = _managed(session, board_id, access, include_unowned)
            provider = BoardProvider(row.provider)
            now = self.clock()
            if enabled and requires_terms_acknowledgement(provider):
                if row.terms_acknowledged_at is None:
                    if not acknowledge_terms:
                        raise ValidationFailed(_acknowledgement_message(provider, row.token))
                    row.terms_acknowledged_by = _actor(access)
                    row.terms_acknowledged_at = now
            row.enabled = enabled
            row.updated_at = now
            session.commit()
            return _board(row)
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    def remove(self, board_id: int, *, access: Access, include_unowned: bool = False) -> JobBoard:
        """Delete a board the caller may manage. Returns what was removed."""
        session = self.session_factory()
        try:
            row = _managed(session, board_id, access, include_unowned)
            removed = _board(row)
            session.delete(row)
            session.commit()
            return removed
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    def seed(self, seeds: Iterable[BoardSeed]) -> SeedReport:
        """Import boards named in the environment, once. Idempotent.

        A board already in the table -- seeded before, added by hand, or
        disabled since -- is left exactly as it is, so re-running the seed
        never undoes a change made through the registry. A Workday board is
        imported *disabled*: naming it in a setting is not a person saying
        they checked the site's terms, so it waits for `boards enable
        --acknowledge-terms`.
        """
        created: list[BoardSeed] = []
        existing: list[BoardSeed] = []
        session = self.session_factory()
        try:
            for seed in seeds:
                if _by_key(session, seed.provider, seed.token) is not None:
                    existing.append(seed)
                    continue
                now = self.clock()
                session.add(
                    JobBoardModel(
                        provider=seed.provider.value,
                        token=seed.token,
                        company=seed.company,
                        enabled=not requires_terms_acknowledgement(seed.provider),
                        crawl_interval_seconds=DEFAULT_CRAWL_INTERVAL_SECONDS,
                        consecutive_failures=0,
                        added_by=SEED_ACTOR,
                        created_at=now,
                        updated_at=now,
                    )
                )
                # Flush per row, so a seed naming one board twice is caught
                # by the lookup above rather than the unique constraint.
                session.flush()
                created.append(seed)
            session.commit()
        except IntegrityError:
            # Another process seeded the same boards between our read and
            # our insert. Its rows count; this import is a no-op.
            session.rollback()
            logger.info("a concurrent board seed committed first; leaving its rows")
            return SeedReport(existing=(*created, *existing))
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()
        for seed in created:
            if requires_terms_acknowledgement(seed.provider):
                logger.warning(
                    "workday site %s was imported from WORKDAY_SITES disabled: check %s and the "
                    "site's terms, then `personalos.cli boards enable <id> --acknowledge-terms`",
                    seed.token,
                    robots_url(seed.provider, seed.token),
                )
        return SeedReport(created=tuple(created), existing=tuple(existing))

    def record(
        self,
        provider: str,
        token: str,
        status: CrawlStatus,
        *,
        posting_count: int | None = None,
        etag: str | None = None,
    ) -> None:
        """Note how one read of a board went. Never raises.

        A board that is not registered (an adapter built from an explicit
        mapping, as tests do) is ignored.
        """
        session = self.session_factory()
        try:
            row = _by_key(session, BoardProvider(provider), token)
            if row is None:
                return
            now = self.clock()
            row.last_crawled_at = now
            row.last_status = CrawlStatus(status).value
            if status is CrawlStatus.OK:
                row.consecutive_failures = 0
                if posting_count is not None:
                    row.posting_count = posting_count
                if etag is not None:
                    row.etag = etag
            else:
                row.consecutive_failures = (row.consecutive_failures or 0) + 1
            row.updated_at = now
            session.commit()
        except Exception:  # noqa: BLE001 - bookkeeping must not fail a search
            session.rollback()
            logger.warning(
                "could not record a crawl of %s board %s", provider, token, exc_info=True
            )
        finally:
            session.close()

    # --- The background crawl ------------------------------------------------

    def claim_crawl(
        self,
        board_id: int,
        *,
        now: datetime,
        schedule: CrawlSchedule,
        lease_seconds: float,
    ) -> JobBoard | None:
        """Claim an enabled, due board for one crawl, or `None` if it may not be crawled now.

        `None` when the board is gone or disabled, not yet due
        (`personalos.domain.discovery.next_crawl_at`), or claimed by a crawl
        younger than `lease_seconds`. The claim is a compare-and-set on the
        row as it was read, so of two workers claiming at once exactly one
        wins; a claim older than the lease belongs to a worker that died, and
        is taken over.
        """
        session = self.session_factory()
        try:
            row = session.get(JobBoardModel, board_id)
            if row is None or not row.enabled:
                return None
            board = _board(row)
            if next_crawl_at(board, schedule) > now:
                return None
            started = row.crawl_started_at
            if started is not None and started > now - timedelta(seconds=lease_seconds):
                return None
            query = session.query(JobBoardModel).filter(
                JobBoardModel.id == board_id,
                JobBoardModel.enabled.is_(True),
                _same(JobBoardModel.crawl_started_at, started),
                _same(JobBoardModel.last_crawled_at, row.last_crawled_at),
            )
            claimed = query.update({"crawl_started_at": now}, synchronize_session=False)
            session.commit()
            return board if claimed == 1 else None
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    def finish_crawl(
        self,
        board_id: int,
        status: CrawlStatus,
        *,
        now: datetime,
        posting_count: int | None = None,
        etag: str | None = None,
        last_modified: str | None = None,
    ) -> None:
        """Write how a crawl went and release its claim.

        `OK` resets `consecutive_failures`, stores `posting_count` when the
        provider gave one, and stores the list's validators (`etag`,
        `last_modified`: the Postgres mirror of the seen-set's, sent back on
        the next crawl); anything else counts one more failure, which backs
        the board off (`effective_interval_seconds`) and keeps the validators.
        """
        session = self.session_factory()
        try:
            row = session.get(JobBoardModel, board_id)
            if row is None:
                return
            row.last_crawled_at = now
            row.last_status = CrawlStatus(status).value
            if status is CrawlStatus.OK:
                row.consecutive_failures = 0
                if posting_count is not None:
                    row.posting_count = posting_count
                row.etag = etag[:255] if etag else None
                row.last_modified = last_modified[:255] if last_modified else None
            else:
                row.consecutive_failures = (row.consecutive_failures or 0) + 1
            row.crawl_started_at = None
            row.updated_at = self.clock()
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    def release_crawl(self, board_id: int, *, claimed_at: datetime) -> None:
        """Drop a claim without recording a crawl (a crawl stopped before it finished).

        Only the claim made at `claimed_at` is dropped, so a crawl that lost
        its claim to another worker cannot release that worker's.
        """
        session = self.session_factory()
        try:
            session.query(JobBoardModel).filter(
                JobBoardModel.id == board_id, JobBoardModel.crawl_started_at == claimed_at
            ).update({"crawl_started_at": None}, synchronize_session=False)
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()


def _same(column, value):
    """`column` holds `value`, `NULL` included."""
    return column.is_(None) if value is None else column == value


def _by_key(session: Session, provider: BoardProvider, token: str) -> JobBoardModel | None:
    return (
        session.query(JobBoardModel)
        .filter(
            JobBoardModel.provider == BoardProvider(provider).value,
            JobBoardModel.token == token,
        )
        .one_or_none()
    )


def _managed(
    session: Session, board_id: int, access: Access, include_unowned: bool
) -> JobBoardModel:
    """The row, if `access` may change it; `NotFound` otherwise, as if it did not exist."""
    row = session.get(JobBoardModel, board_id)
    if row is None or not (include_unowned or _owns(access, row)):
        raise NotFound(f"job board {board_id} not found")
    return row


def _owns(access: Access, row: JobBoardModel) -> bool:
    if owner_of(access) is None:  # SYSTEM_ACCESS
        return True
    return isinstance(access, ActorScope) and row.added_by == access.actor_id


def _actor(access: Access) -> str:
    return access.actor_id if isinstance(access, ActorScope) else "system"


def _acknowledgement_message(provider: BoardProvider, token: str) -> str:
    return (
        f"{provider.value} sites are opt-in per employer: check {robots_url(provider, token)} "
        f"and the site's terms, then acknowledge that you have (--acknowledge-terms, or "
        f'"acknowledge_terms": true)'
    )


def _board(row: JobBoardModel) -> JobBoard:
    return JobBoard(
        id=row.id,
        provider=BoardProvider(row.provider),
        token=row.token,
        company=row.company,
        enabled=bool(row.enabled),
        crawl_interval_seconds=row.crawl_interval_seconds,
        last_crawled_at=row.last_crawled_at,
        last_status=CrawlStatus(row.last_status) if row.last_status else None,
        consecutive_failures=row.consecutive_failures or 0,
        posting_count=row.posting_count,
        etag=row.etag,
        added_by=row.added_by,
        terms_acknowledged_by=row.terms_acknowledged_by,
        terms_acknowledged_at=row.terms_acknowledged_at,
        created_at=row.created_at,
        updated_at=row.updated_at,
    )


__all__ = ["SqlJobBoardStore"]
