"""Background job discovery: the sweep that queues due boards, and the loop that crawls them.

Until this, postings arrived only when someone ran a Job Search, which read
every board live, one after another, and capped the run at 500 postings after
fetching them all. Now the worker keeps the catalog current on its own:

- **`DiscoverySweep`** runs every minute (a `ScheduledSweep`). It reads the
  enabled boards from `job_boards` and queues each one that is due --
  `personalos.domain.discovery.next_crawl_at`: its interval (6 hours by
  default) after its last crawl, stretched by a jitter fixed per cycle and
  doubled for each consecutive failure. It looks one sweep ahead, so a board
  is popped at its due time rather than up to a minute late.
- **`CrawlLoop`** drains the queue with `concurrency` tasks. Each pops a due
  board, takes the board's lock, claims it in Postgres (which refuses a board
  that is not due or that another crawl holds), lists its postings through
  the gateway (`job_providers.crawl_board`, paced per host), normalizes them
  -- requirement extraction included -- writes them to the catalog, and
  records how the board answered.

**Incremental.** Each crawl starts from the board's seen-set
(`KnownPostings`: every posting's version and content hash, and the list's
`ETag` / `Last-Modified`), kept in Redis and mirrored in Postgres. The list
request is conditional, and only postings that are new or whose version
moved are fetched (a Greenhouse or Workday detail request each), normalized
and written; the rest are only marked seen. A board that did not change
costs one list request.

**Lifecycle.** After a successful crawl the catalog reconciles the listing
(`SqlPostingCatalog.reconcile`): what was listed is seen (and reopened if it
was closed); an open posting missing from `CLOSE_AFTER_MISSED_CRAWLS`
successful crawls in a row is closed. A failed crawl reconciles nothing, so
it never closes a posting. Each change stages its `posting.*` event.

**Discovery never acts.** It reads boards and writes `job_postings` and
`job_boards`; it holds no action executor, proposes no `ActionIntent` and
starts no workflow. Applying is a Job Search run, through its approval
interrupt, as before.

**Crashing is safe.** A crawl that dies after listing a board and before
recording it leaves the board claimed; the claim lapses after the crawl
lease, the board is due again, and the replay lands on the same catalog rows
(`job_postings.dedupe_key`), so nothing is duplicated. The working state
(`apps.worker.discovery_state`) can be lost outright: the next sweep rebuilds
the queue from Postgres.
"""

import asyncio
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from typing import Any, Protocol

from apps.worker.discovery_state import (
    BoardLock,
    CrawlQueue,
    DiscoveryState,
    SeenSets,
    local_discovery_state,
    redis_discovery_state,
)
from personalos.domain.discovery import (
    DEFAULT_CRAWL_CONCURRENCY,
    DEFAULT_CRAWL_LEASE_SECONDS,
    DEFAULT_MAX_POSTINGS_PER_BOARD,
    DEFAULT_SCHEDULE,
    DEFAULT_SWEEP_SECONDS,
    BoardLister,
    BoardListing,
    CrawlSchedule,
    KnownPostings,
    SeenPosting,
    next_crawl_at,
)
from personalos.domain.job_boards import BoardProvider, CrawlStatus, JobBoard
from personalos.domain.job_search import NormalizedPosting, PersistedPosting
from personalos.graphs.job_search import PostingNormalizer
from personalos.observability import metrics
from personalos.observability.metrics import FetchOutcome, Metric, PostingChange

logger = logging.getLogger(__name__)


class BoardStore(Protocol):
    """The parts of `SqlJobBoardStore` discovery uses."""

    def boards(self, *, enabled_only: bool = False) -> list[JobBoard]: ...

    def claim_crawl(
        self, board_id: int, *, now: datetime, schedule: CrawlSchedule, lease_seconds: float
    ) -> JobBoard | None: ...

    def finish_crawl(
        self,
        board_id: int,
        status: CrawlStatus,
        *,
        now: datetime,
        posting_count: int | None = None,
        etag: str | None = None,
        last_modified: str | None = None,
    ) -> None: ...

    def release_crawl(self, board_id: int, *, claimed_at: datetime) -> None: ...


class PostingWriter(Protocol):
    """Where a crawl's postings go, and what it starts from: `SqlPostingCatalog`."""

    async def observe(
        self, postings: Sequence[NormalizedPosting], *, seen_at: datetime
    ) -> Sequence[PersistedPosting]: ...

    async def reconcile(
        self, source: str, board: str, listing: BoardListing, *, seen_at: datetime
    ) -> Any: ...

    async def known(self, source: str, board: str) -> KnownPostings: ...


class DiscoverySweep:
    """Queues every enabled board that is due now or before the next sweep."""

    def __init__(
        self,
        store: BoardStore,
        queue: CrawlQueue,
        *,
        schedule: CrawlSchedule = DEFAULT_SCHEDULE,
        lookahead_seconds: float = DEFAULT_SWEEP_SECONDS,
        clock: Callable[[], datetime] = datetime.utcnow,
    ):
        self.store = store
        self.queue = queue
        self.schedule = schedule
        self.lookahead = timedelta(seconds=lookahead_seconds)
        self.clock = clock

    async def sweep(self) -> int:
        """Queue the boards due by the next sweep, each at its due time. Returns how many."""
        horizon = self.clock() + self.lookahead
        boards = await asyncio.to_thread(self.store.boards, enabled_only=True)
        queued = 0
        for board in boards:
            due = next_crawl_at(board, self.schedule)
            if due <= horizon:
                await self.queue.schedule(board.id, due)
                queued += 1
        return queued


#: What became of one popped board.
CRAWLED = "crawled"
FAILED = "failed"
LOCKED = "locked"
NOT_DUE = "not_due"


@dataclass(frozen=True)
class CrawlOutcome:
    """One board taken off the queue, and what the crawl did with it."""

    board_id: int
    outcome: str
    status: CrawlStatus | None = None
    #: Postings fetched and written: new or changed since the last crawl.
    postings: int = 0
    created: int = 0
    changed: int = 0
    #: Postings the board listed, fetched or not.
    listed: int = 0
    closed: int = 0
    reopened: int = 0
    error: str | None = None


class CrawlLoop:
    """Drains the crawl queue with `concurrency` tasks, one board at a time each."""

    def __init__(
        self,
        *,
        store: BoardStore,
        queue: CrawlQueue,
        lock: BoardLock,
        lister: BoardLister,
        catalog: PostingWriter,
        normalizer: PostingNormalizer,
        queries: Callable[[], Sequence[str]] = lambda: (),
        schedule: CrawlSchedule = DEFAULT_SCHEDULE,
        concurrency: int = DEFAULT_CRAWL_CONCURRENCY,
        lease_seconds: float = DEFAULT_CRAWL_LEASE_SECONDS,
        max_postings_per_board: int = DEFAULT_MAX_POSTINGS_PER_BOARD,
        idle_seconds: float = 1.0,
        clock: Callable[[], datetime] = datetime.utcnow,
        seen_sets: SeenSets | None = None,
    ):
        """Wire the crawl. `queries` gives the search texts a Workday board is crawled with.

        `seen_sets` keeps each board's seen-set between crawls (Redis);
        without it each crawl reads it from Postgres.
        """
        if concurrency < 1:
            raise ValueError("concurrency must be at least 1")
        if max_postings_per_board < 1:
            raise ValueError("max_postings_per_board must be at least 1")
        self.store = store
        self.queue = queue
        self.lock = lock
        self.lister = lister
        self.catalog = catalog
        self.normalizer = normalizer
        self.queries = queries
        self.schedule = schedule
        self.concurrency = concurrency
        self.lease_seconds = lease_seconds
        self.max_postings_per_board = max_postings_per_board
        self.idle_seconds = idle_seconds
        self.clock = clock
        self.seen_sets = seen_sets

    async def run(self, stop: asyncio.Event) -> None:
        """Crawl until `stop` is set, `concurrency` boards at a time."""
        await asyncio.gather(*(self._drain(stop) for _ in range(self.concurrency)))

    async def run_until_idle(self) -> list[CrawlOutcome]:
        """Crawl every board due now, `concurrency` at a time, then return. For tests and CLI."""
        outcomes: list[CrawlOutcome] = []

        async def drain() -> None:
            while (outcome := await self.step()) is not None:
                outcomes.append(outcome)

        await asyncio.gather(*(drain() for _ in range(self.concurrency)))
        return outcomes

    async def _drain(self, stop: asyncio.Event) -> None:
        while not stop.is_set():
            try:
                outcome = await self.step()
            except Exception:
                logger.exception("a discovery crawl failed; carrying on with the next board")
                outcome = None
            if outcome is None:
                await self._idle(stop)

    async def _idle(self, stop: asyncio.Event) -> None:
        """Wait for the next due board, a stop, or `idle_seconds`, whichever is first."""
        timeout = self.idle_seconds
        try:
            due = await self.queue.next_due()
        except Exception:
            logger.warning("the discovery queue could not be read", exc_info=True)
            due = None
        if due is not None:
            timeout = min(timeout, max(0.0, (due - self.clock()).total_seconds()))
        try:
            await asyncio.wait_for(stop.wait(), timeout=max(timeout, 0.01))
        except asyncio.TimeoutError:
            pass

    async def step(self) -> CrawlOutcome | None:
        """Crawl the earliest due board, or return `None` when none is due."""
        board_id = await self.queue.pop_due(self.clock())
        if board_id is None:
            return None
        return await self.crawl(board_id)

    async def crawl(self, board_id: int) -> CrawlOutcome:
        """Crawl one board, if this worker can take it and it is due."""
        token = await self.lock.acquire(board_id, self.lease_seconds)
        if token is None:
            return CrawlOutcome(board_id, LOCKED)
        try:
            claimed_at = self.clock()
            board = await asyncio.to_thread(
                self.store.claim_crawl,
                board_id,
                now=claimed_at,
                schedule=self.schedule,
                lease_seconds=self.lease_seconds,
            )
            if board is None:
                return CrawlOutcome(board_id, NOT_DUE)
            try:
                return await self._crawl_claimed(board, claimed_at)
            except asyncio.CancelledError:
                # Stopping mid-crawl: give the board back now rather than
                # leave it claimed for a whole lease.
                await asyncio.shield(
                    asyncio.to_thread(self.store.release_crawl, board_id, claimed_at=claimed_at)
                )
                raise
        finally:
            await self.lock.release(board_id, token)

    async def _crawl_claimed(self, board: JobBoard, claimed_at: datetime) -> CrawlOutcome:
        queries: Sequence[str] = ()
        if board.provider is BoardProvider.WORKDAY:
            queries = await asyncio.to_thread(self.queries)
        known = await self._known(board)
        try:
            listing = await self.lister.list_board(board, queries=queries, known=known)
        except Exception as exc:  # noqa: BLE001 - a board that cannot be read is a failed crawl
            logger.warning(
                "discovery: %s board %s could not be read: %s",
                board.provider.value,
                board.token,
                exc,
            )
            # Nothing is reconciled: a failed crawl never closes a posting.
            await asyncio.to_thread(
                self.store.finish_crawl, board.id, CrawlStatus.FAILED, now=claimed_at
            )
            record_fetch(board, FetchOutcome.FAILED)
            return CrawlOutcome(board.id, FAILED, CrawlStatus.FAILED, error=str(exc))

        if listing.status is not CrawlStatus.OK:
            await asyncio.to_thread(
                self.store.finish_crawl, board.id, listing.status, now=claimed_at
            )
            record_fetch(
                board,
                FetchOutcome.NOT_FOUND
                if listing.status is CrawlStatus.NOT_FOUND
                else FetchOutcome.FAILED,
            )
            return CrawlOutcome(board.id, CRAWLED, listing.status)

        raws = listing.postings[: self.max_postings_per_board]
        if len(listing.postings) > len(raws):
            logger.info(
                "discovery: kept %s of %s postings from %s board %s",
                len(raws),
                len(listing.postings),
                board.provider.value,
                board.token,
            )
        normalized = [
            posting.model_copy(update={"board": board.token})
            for posting in (self.normalizer.normalize(raw) for raw in raws)
            if posting
        ]
        persisted = await self.catalog.observe(normalized, seen_at=claimed_at)
        listing = _unfetched_unversioned(listing, normalized)
        result = await self.catalog.reconcile(
            board.provider.value, board.token, listing, seen_at=claimed_at
        )
        await self._save_known(board, known, listing, normalized, result)
        await asyncio.to_thread(
            self.store.finish_crawl,
            board.id,
            listing.status,
            now=claimed_at,
            posting_count=listing.posting_count,
            etag=listing.etag,
            last_modified=listing.last_modified,
        )
        outcome = CrawlOutcome(
            board.id,
            CRAWLED,
            listing.status,
            postings=len(normalized),
            created=sum(1 for item in persisted if item.created),
            changed=sum(1 for item in persisted if item.changed),
            listed=getattr(result, "seen", 0),
            closed=len(getattr(result, "closed", ())),
            reopened=len(getattr(result, "reopened", ()))
            + sum(1 for item in persisted if item.reopened),
        )
        record_fetch(board, FetchOutcome.NOT_MODIFIED if listing.not_modified else FetchOutcome.OK)
        record_postings(board, outcome)
        return outcome

    async def _known(self, board: JobBoard) -> KnownPostings:
        """The board's seen-set: from Redis when it has one, else from its Postgres mirror."""
        if self.seen_sets is not None:
            try:
                cached = await self.seen_sets.load(board.id)
            except Exception:  # noqa: BLE001 - Redis is a cache here; Postgres has it all
                logger.warning(
                    "discovery: seen-set of board %s unreadable", board.id, exc_info=True
                )
                cached = None
            if cached is not None:
                return cached
        return await self.catalog.known(board.provider.value, board.token)

    async def _save_known(
        self,
        board: JobBoard,
        known: KnownPostings,
        listing: BoardListing,
        written: Sequence[NormalizedPosting],
        result: Any,
    ) -> None:
        """Keep what this crawl saw as the board's seen-set for the next one (Redis only)."""
        if self.seen_sets is None:
            return
        updated = next_known(known, listing, written, unknown=getattr(result, "unknown", ()))
        try:
            await self.seen_sets.save(board.id, updated)
        except Exception:  # noqa: BLE001 - the next crawl rebuilds it from Postgres
            logger.warning("discovery: seen-set of board %s not saved", board.id, exc_info=True)
            try:
                await self.seen_sets.forget(board.id)
            except Exception:  # noqa: BLE001
                pass


def record_fetch(board: JobBoard, outcome: FetchOutcome) -> None:
    """Count one read of `board`. Labelled by provider only: never the token or company."""
    metrics.add(Metric.DISCOVERY_FETCHES, provider=board.provider, outcome=outcome)


def record_postings(board: JobBoard, outcome: CrawlOutcome) -> None:
    """Count what one successful crawl of `board` did to the catalog, by change."""
    changes = {
        PostingChange.NEW: outcome.created,
        PostingChange.UPDATED: outcome.changed + outcome.reopened,
        PostingChange.CLOSED: outcome.closed,
    }
    for change, count in changes.items():
        if count:
            metrics.add(Metric.DISCOVERY_POSTINGS, count, provider=board.provider, change=change)


def prime_discovery_metrics() -> None:
    """Start the discovery counters at zero for every provider, outcome, change and verdict.

    So the Discovery dashboard and its error rate read 0, not no data, before
    the first board fails or the first match is stored.
    """
    from personalos.domain.job_search import Recommendation

    metrics.prime(
        Metric.DISCOVERY_FETCHES,
        (
            {"provider": provider, "outcome": outcome}
            for provider in BoardProvider
            for outcome in FetchOutcome
        ),
    )
    metrics.prime(
        Metric.DISCOVERY_POSTINGS,
        (
            {"provider": provider, "change": change}
            for provider in BoardProvider
            for change in PostingChange
        ),
    )
    metrics.prime(
        Metric.DISCOVERY_MATCHES,
        ({"recommendation": recommendation} for recommendation in Recommendation),
    )


def next_known(
    known: KnownPostings,
    listing: BoardListing,
    written: Sequence[NormalizedPosting],
    *,
    unknown: Sequence[str] = (),
) -> KnownPostings:
    """The seen-set the next crawl of the board starts from, after this one.

    Every listed posting at its listed version, with the content hash of
    what was written for it (or what was known). Left out, so the next crawl
    fetches them: a posting with no row behind it (`unknown`), and one listed
    without a version that was not known before. A posting an incomplete
    listing did not list, and did not find gone, stays as it was known.
    """
    if listing.not_modified:
        return replace(known, etag=listing.etag, last_modified=listing.last_modified)
    hashes = {posting.source_job_id: posting.content_hash for posting in written}
    skip = set(unknown)
    listed = listing.listed_versions()
    seen: dict[str, SeenPosting] = {}
    for source_job_id, version in listed.items():
        previous = known.seen.get(source_job_id)
        if source_job_id in skip:
            continue
        if version is None:
            if previous is not None:
                seen[source_job_id] = previous
            continue
        content_hash = hashes.get(source_job_id) or (previous.content_hash if previous else None)
        seen[source_job_id] = SeenPosting(version=version, content_hash=content_hash)
    if not listing.complete:
        gone = set(listing.gone)
        for source_job_id, previous in known.seen.items():
            if source_job_id not in listed and source_job_id not in gone:
                seen.setdefault(source_job_id, previous)
    return KnownPostings(etag=listing.etag, last_modified=listing.last_modified, seen=seen)


def _unfetched_unversioned(
    listing: BoardListing, written: Sequence[NormalizedPosting]
) -> BoardListing:
    """The listing, with no version for a posting it returned that was not written.

    A posting over `max_postings_per_board`, or one the normalizer dropped,
    was listed but not stored: it is seen, and recording its version would
    keep the next crawl from fetching it.
    """
    written_ids = {posting.source_job_id for posting in written}
    dropped = {
        str(raw.payload.get("id")) for raw in listing.postings if raw.payload.get("id") is not None
    } - written_ids
    if not dropped:
        return listing
    listed = listing.listed_versions()
    for source_job_id in dropped:
        if source_job_id in listed:
            listed[source_job_id] = None
    return replace(listing, listed=listed)


@dataclass(frozen=True)
class Discovery:
    """A worker's sweep and crawl loop, sharing one queue."""

    sweep: DiscoverySweep
    loop: CrawlLoop
    state: DiscoveryState


def schedule_from_settings(settings: Any) -> CrawlSchedule:
    """The crawl schedule `settings` describes."""
    return CrawlSchedule(
        jitter_fraction=settings.discovery_jitter_fraction,
        initial_spread_seconds=settings.discovery_initial_spread_seconds,
        max_backoff_seconds=settings.discovery_max_backoff_seconds,
    )


def build_discovery_state(settings: Any, client_factory: Callable[[], Any]) -> DiscoveryState:
    """Redis state when `DISCOVERY_STATE` (or `EVENT_TRANSPORT=redis`) asks for it, else in-process."""
    overrides = settings.discovery_host_intervals
    if settings.discovery_uses_redis():
        return redis_discovery_state(
            client_factory(), settings.discovery_redis_prefix, overrides=overrides
        )
    return local_discovery_state(overrides=overrides)


def build_discovery(
    session_factory: Callable[[], Any],
    *,
    state: DiscoveryState | None = None,
    lister: BoardLister | None = None,
    clock: Callable[[], datetime] | None = None,
) -> Discovery:
    """The worker's discovery, wired to the real stores, gateway and boards.

    `state` and `lister` replace the configured ones (tests pass in-process
    state, or a lister over a mock transport).
    """
    from personalos.bootstrap import (
        build_board_lister,
        build_discovery_redis_client,
        build_job_board_store,
        build_policy_engine,
        build_posting_catalog,
        build_search_profile_store,
    )
    from personalos.config import settings
    from personalos.graphs.job_search import DictPostingNormalizer

    state = state or build_discovery_state(settings, build_discovery_redis_client)
    lister = lister or build_board_lister(state.pacer, policy=build_policy_engine(session_factory))
    clock_kwargs = {"clock": clock} if clock is not None else {}
    schedule = schedule_from_settings(settings)
    store = build_job_board_store(session_factory)
    profiles = build_search_profile_store(session_factory)
    sweep = DiscoverySweep(
        store,
        state.queue,
        schedule=schedule,
        lookahead_seconds=settings.discovery_sweep_seconds,
        **clock_kwargs,
    )
    loop = CrawlLoop(
        store=store,
        queue=state.queue,
        lock=state.lock,
        seen_sets=state.seen,
        lister=lister,
        catalog=build_posting_catalog(session_factory),
        normalizer=DictPostingNormalizer(),
        queries=profiles.discovery_queries,
        schedule=schedule,
        concurrency=settings.discovery_concurrency,
        lease_seconds=settings.discovery_lease_seconds,
        max_postings_per_board=settings.discovery_max_postings_per_board,
        **clock_kwargs,
    )
    logger.info(
        "job discovery: %s crawl(s) at once, working state %s", loop.concurrency, state.kind
    )
    return Discovery(sweep=sweep, loop=loop, state=state)


__all__ = [
    "CRAWLED",
    "FAILED",
    "LOCKED",
    "NOT_DUE",
    "CrawlLoop",
    "CrawlOutcome",
    "Discovery",
    "DiscoverySweep",
    "build_discovery",
    "build_discovery_state",
    "next_known",
    "prime_discovery_metrics",
    "record_fetch",
    "record_postings",
    "schedule_from_settings",
]
