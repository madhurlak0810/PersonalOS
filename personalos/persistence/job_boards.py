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
"""

import logging
from collections.abc import Callable, Iterable
from datetime import datetime

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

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
from personalos.persistence.models import JobBoardModel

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

    # --- Writes --------------------------------------------------------------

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
