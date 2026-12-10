"""Board health: whether each job board is answering, and how far behind the crawl is.

The crawl records how each board answered (`JobBoard.last_status`,
`consecutive_failures`, `last_crawled_at`, `posting_count`); this module
turns that into what an operator needs to act on:

- **Failing.** A board whose crawls keep failing. How long it has failed is
  worked out from `consecutive_failures` and `last_crawled_at`: the failed
  crawls were spaced by the backed-off interval
  (`personalos.domain.discovery.effective_interval_seconds`), so the first of
  them was that many intervals before the last one. Past the window
  (`DISCOVERY_BOARD_FAILING_SECONDS`, 24 hours by default) the board is
  `down`; before it, `degraded`, and the crawl keeps retrying.
- **Not found.** The provider says the board does not exist: its token was
  removed or renamed. `down` straight away -- no retry will fix it.
- **Emptied.** The last crawl answered, but listed no postings, while the
  board listed at least `DISCOVERY_EMPTY_BOARD_MIN_POSTINGS` in the week
  before: the provider's API may have changed, or the board's token been
  revoked. `degraded`.

Every board that is not healthy carries the same action: **remove or
re-validate** it (`DELETE /v1/boards/{id}`, `POST /v1/boards/{id}/validate`).

**Crawl lag** is how long the most overdue enabled board has been due
(`next_crawl_at`). A crawl takes seconds, so lag above a few minutes means
the sweep is not queueing boards or no worker is draining the queue.

Only ids, counts, durations and provider names leave this module for
metrics; a board's token and company are shown in the API's own views, never
as a metric label.
"""

from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum

from pydantic import BaseModel, ConfigDict

from personalos.domain.discovery import (
    DEFAULT_SCHEDULE,
    CrawlSchedule,
    effective_interval_seconds,
    next_crawl_at,
)
from personalos.domain.job_boards import BoardProvider, CrawlStatus, JobBoard

#: How long a board must have failed every crawl before it counts as down.
DEFAULT_FAILING_AFTER_SECONDS = 24 * 3600
#: A board that listed at least this many postings in the lookback window
#: and then lists none has probably not emptied overnight.
DEFAULT_EMPTY_BOARD_MIN_POSTINGS = 10
#: How far back "normally lists many" looks.
EMPTY_BOARD_LOOKBACK = timedelta(days=7)


class BoardHealthStatus(str, Enum):
    """How a board is doing, in the integration health vocabulary."""

    HEALTHY = "healthy"
    DEGRADED = "degraded"
    DOWN = "down"


class BoardProblem(str, Enum):
    """Why a board is not healthy."""

    FAILING = "failing"
    NOT_FOUND = "not_found"
    EMPTIED = "emptied"


#: The one action an unhealthy board offers.
REMOVE_OR_REVALIDATE = "remove_or_revalidate"


class BoardHealth(BaseModel):
    """One enabled board's health, as the integrations and failures views show it."""

    model_config = ConfigDict(frozen=True)

    board_id: int
    provider: BoardProvider
    #: The board's token on its provider: a public slug, not a credential.
    #: Named `board`, as postings name it, so no client mistakes it for one.
    board: str
    company: str
    status: BoardHealthStatus
    problem: BoardProblem | None = None
    #: A sentence for a person; built from counts and durations only.
    reason: str | None = None
    #: `remove_or_revalidate` while not healthy; absent when healthy.
    action: str | None = None
    consecutive_failures: int = 0
    #: How long every crawl has failed, from `consecutive_failures` and
    #: `last_crawled_at`; 0 while the last crawl succeeded.
    failing_for_seconds: float = 0.0
    last_crawled_at: datetime | None = None
    last_status: CrawlStatus | None = None
    posting_count: int | None = None
    #: Postings the board listed within `EMPTY_BOARD_LOOKBACK`, when it was asked.
    recent_postings: int | None = None

    @property
    def healthy(self) -> bool:
        """Whether nothing needs doing about this board."""
        return self.status is BoardHealthStatus.HEALTHY


@dataclass(frozen=True)
class DiscoveryHealth:
    """Every enabled board's health, and the crawl lag, as of one moment."""

    taken_at: datetime
    #: Seconds the most overdue enabled board has been due; 0 when none is overdue.
    lag_seconds: float = 0.0
    boards: tuple[BoardHealth, ...] = ()
    #: How long a board must fail before it counts in `failing_by_provider`.
    failing_after_seconds: float = DEFAULT_FAILING_AFTER_SECONDS
    _providers: tuple[BoardProvider, ...] = field(default=tuple(BoardProvider), repr=False)

    def failing_by_provider(self) -> dict[str, int]:
        """Boards that have failed every crawl for the whole window, per provider (zeros too)."""
        counts = Counter(
            board.provider.value
            for board in self.boards
            if board.failing_for_seconds >= self.failing_after_seconds
        )
        return {provider.value: counts.get(provider.value, 0) for provider in self._providers}

    def emptied_by_provider(self) -> dict[str, int]:
        """Boards that suddenly listed no postings, per provider (zeros too)."""
        counts = Counter(
            board.provider.value for board in self.boards if board.problem is BoardProblem.EMPTIED
        )
        return {provider.value: counts.get(provider.value, 0) for provider in self._providers}

    def unhealthy(self) -> list[BoardHealth]:
        """The boards that need a person, worst first."""
        order = {BoardHealthStatus.DOWN: 0, BoardHealthStatus.DEGRADED: 1}
        return sorted(
            (board for board in self.boards if not board.healthy),
            key=lambda board: (order[board.status], -board.failing_for_seconds, board.board_id),
        )


def failing_for_seconds(
    board: JobBoard, now: datetime, schedule: CrawlSchedule = DEFAULT_SCHEDULE
) -> float:
    """How long every crawl of `board` has failed; 0 if the last one succeeded.

    The failed crawls were spaced by the interval backed off for the
    failures before each, so the first failure was the sum of those
    intervals before the last; the jitter is left out, which makes this a
    slight underestimate and never an overestimate.
    """
    failures = board.consecutive_failures
    if failures <= 0 or board.last_crawled_at is None or board.last_status is CrawlStatus.OK:
        return 0.0
    before_last = sum(
        effective_interval_seconds(board.model_copy(update={"consecutive_failures": k}), schedule)
        for k in range(1, failures)
    )
    since_last = max((now - board.last_crawled_at).total_seconds(), 0.0)
    return before_last + since_last


def crawl_lag_seconds(
    boards: Iterable[JobBoard], now: datetime, schedule: CrawlSchedule = DEFAULT_SCHEDULE
) -> float:
    """How long the most overdue enabled board has been due; 0 when none is overdue."""
    overdue = [
        (now - next_crawl_at(board, schedule)).total_seconds() for board in boards if board.enabled
    ]
    return max([0.0, *overdue])


def _hours(seconds: float) -> str:
    hours = seconds / 3600
    return f"{hours:.0f} hour{'s' if round(hours) != 1 else ''}"


def assess_board(
    board: JobBoard,
    now: datetime,
    *,
    schedule: CrawlSchedule = DEFAULT_SCHEDULE,
    failing_after_seconds: float = DEFAULT_FAILING_AFTER_SECONDS,
    recent_postings: int | None = None,
    empty_min_postings: int = DEFAULT_EMPTY_BOARD_MIN_POSTINGS,
) -> BoardHealth:
    """`board`'s health as of `now`.

    `recent_postings` is how many postings the board listed within
    `EMPTY_BOARD_LOOKBACK`; given only for a board whose last crawl listed
    none, it decides whether that is a sudden drop.
    """
    failing_for = failing_for_seconds(board, now, schedule)
    status = BoardHealthStatus.HEALTHY
    problem: BoardProblem | None = None
    reason: str | None = None
    failures = board.consecutive_failures
    if board.last_status is CrawlStatus.NOT_FOUND:
        status, problem = BoardHealthStatus.DOWN, BoardProblem.NOT_FOUND
        reason = "The provider says this board does not exist: its token was removed or renamed."
    elif failures > 0 and failing_for >= failing_after_seconds:
        status, problem = BoardHealthStatus.DOWN, BoardProblem.FAILING
        reason = f"Every crawl has failed for {_hours(failing_for)} ({failures} in a row)."
    elif failures > 0:
        status, problem = BoardHealthStatus.DEGRADED, BoardProblem.FAILING
        reason = (
            f"The last {failures} crawl{'s' if failures != 1 else ''} failed; "
            "the crawl retries with backoff."
        )
    elif (
        board.last_status is CrawlStatus.OK
        and board.posting_count == 0
        and recent_postings is not None
        and recent_postings >= empty_min_postings
    ):
        status, problem = BoardHealthStatus.DEGRADED, BoardProblem.EMPTIED
        reason = (
            f"The last crawl listed no postings, though {recent_postings} were listed in the "
            f"last {EMPTY_BOARD_LOOKBACK.days} days: the provider's API may have changed or "
            "the board's token been revoked."
        )
    return BoardHealth(
        board_id=board.id,
        provider=board.provider,
        board=board.token,
        company=board.company,
        status=status,
        problem=problem,
        reason=reason,
        action=None if status is BoardHealthStatus.HEALTHY else REMOVE_OR_REVALIDATE,
        consecutive_failures=failures,
        failing_for_seconds=failing_for,
        last_crawled_at=board.last_crawled_at,
        last_status=board.last_status,
        posting_count=board.posting_count,
        recent_postings=recent_postings,
    )


def assess_discovery(
    boards: Iterable[JobBoard],
    now: datetime,
    *,
    schedule: CrawlSchedule = DEFAULT_SCHEDULE,
    failing_after_seconds: float = DEFAULT_FAILING_AFTER_SECONDS,
    recent_postings: Mapping[int, int] | None = None,
    empty_min_postings: int = DEFAULT_EMPTY_BOARD_MIN_POSTINGS,
) -> DiscoveryHealth:
    """Every enabled board's health, and the crawl lag. Disabled boards are left out."""
    enabled = [board for board in boards if board.enabled]
    recent = recent_postings or {}
    return DiscoveryHealth(
        taken_at=now,
        lag_seconds=crawl_lag_seconds(enabled, now, schedule),
        boards=tuple(
            assess_board(
                board,
                now,
                schedule=schedule,
                failing_after_seconds=failing_after_seconds,
                recent_postings=recent.get(board.id),
                empty_min_postings=empty_min_postings,
            )
            for board in enabled
        ),
        failing_after_seconds=failing_after_seconds,
    )


__all__ = [
    "DEFAULT_EMPTY_BOARD_MIN_POSTINGS",
    "DEFAULT_FAILING_AFTER_SECONDS",
    "EMPTY_BOARD_LOOKBACK",
    "REMOVE_OR_REVALIDATE",
    "BoardHealth",
    "BoardHealthStatus",
    "BoardProblem",
    "DiscoveryHealth",
    "assess_board",
    "assess_discovery",
    "crawl_lag_seconds",
    "failing_for_seconds",
]
