"""Background job discovery: when each board is crawled, and what one crawl returns.

Discovery used to happen only inside a Job Search run, which read every board
live. It now runs in the worker (`apps.worker.discovery`): a sweep finds the
boards that are due and queues them, a crawl loop reads each one at the pace
its host allows, and the postings land in the `job_postings` catalog, where a
run reads them back (`PostingSource`). This module holds the rules every
piece of that agrees on, with no I/O:

- **When a board is due** (`next_crawl_at`). A board is crawled every
  `crawl_interval_seconds`, plus a jitter that is stable for one cycle -- it
  is derived from the board and its last crawl, not drawn afresh on every
  sweep -- so many boards added at once spread out instead of firing
  together, and every worker computes the same due time. Jitter only ever
  adds: a board is never crawled more often than its interval. A board that
  keeps failing backs off: each consecutive failure doubles the wait, up to
  `max_backoff_seconds`.
- **What a crawl returns** (`BoardListing`): every posting the board lists,
  unfiltered. Filtering against a profile happens when a run reads the
  catalog (`matches_profile`), so one crawl serves every candidate.
- **How requests are paced** (`HostPacer`): per host, shared by every worker,
  because many boards share one API host (every Greenhouse board is
  `boards-api.greenhouse.io`).

Discovery reads boards and stores postings. It never proposes, approves or
executes an action: applying is still a Job Search run, through its approval
interrupt.
"""

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Protocol

from personalos.domain.job_boards import CrawlStatus, JobBoard
from personalos.domain.job_search import RawPosting, SearchProfile
from personalos.domain.skills import fold_text, mentions, title_matches_role

#: How often the sweep looks for due boards.
DEFAULT_SWEEP_SECONDS = 60
#: Jitter added to a board's interval, as a fraction of it: up to 10% later.
DEFAULT_JITTER_FRACTION = 0.1
#: A board never crawled is due within this long of being added, spread by jitter.
DEFAULT_INITIAL_SPREAD_SECONDS = 300
#: The longest a failing board's backoff grows to.
DEFAULT_MAX_BACKOFF_SECONDS = 7 * 24 * 3600
#: How long a crawl may hold its board before another worker may take it over.
DEFAULT_CRAWL_LEASE_SECONDS = 15 * 60
#: Most postings one crawl of one board keeps.
DEFAULT_MAX_POSTINGS_PER_BOARD = 2000
#: How recently a posting must have been listed for a run to read it.
DEFAULT_POSTING_WINDOW_DAYS = 14
#: Concurrent crawls per worker.
DEFAULT_CRAWL_CONCURRENCY = 4
#: The most doublings a failing board's interval gets, before the cap applies.
_MAX_BACKOFF_DOUBLINGS = 16


@dataclass(frozen=True)
class CrawlSchedule:
    """The knobs `next_crawl_at` reads. Every worker must use the same values."""

    jitter_fraction: float = DEFAULT_JITTER_FRACTION
    initial_spread_seconds: float = DEFAULT_INITIAL_SPREAD_SECONDS
    max_backoff_seconds: float = DEFAULT_MAX_BACKOFF_SECONDS

    def __post_init__(self) -> None:
        if not 0 <= self.jitter_fraction <= 1:
            raise ValueError("jitter_fraction must be between 0 and 1")
        if self.initial_spread_seconds < 0 or self.max_backoff_seconds <= 0:
            raise ValueError("initial_spread_seconds and max_backoff_seconds must be positive")


#: The schedule every worker uses unless it is configured otherwise.
DEFAULT_SCHEDULE = CrawlSchedule()


def stable_fraction(*parts: Any) -> float:
    """A number in [0, 1) fixed by `parts`: the same inputs give it on every worker."""
    digest = hashlib.sha256("|".join(str(part) for part in parts).encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def effective_interval_seconds(board: JobBoard, schedule: CrawlSchedule) -> float:
    """The board's interval, doubled for each consecutive failure, up to the backoff cap.

    The cap never shortens a board's own interval: a weekly board stays weekly.
    """
    interval = float(board.crawl_interval_seconds)
    failures = min(max(board.consecutive_failures, 0), _MAX_BACKOFF_DOUBLINGS)
    if failures == 0:
        return interval
    return max(interval, min(interval * 2**failures, schedule.max_backoff_seconds))


def next_crawl_at(board: JobBoard, schedule: CrawlSchedule = DEFAULT_SCHEDULE) -> datetime:
    """When `board` is next due: never sooner than its (backed-off) interval after the last crawl.

    A board never crawled is due shortly after it was added, at a jittered
    point within `initial_spread_seconds`.
    """
    if board.last_crawled_at is None:
        spread = schedule.initial_spread_seconds * stable_fraction(board.id, "first")
        return board.created_at + timedelta(seconds=spread)
    interval = effective_interval_seconds(board, schedule)
    jitter = schedule.jitter_fraction * stable_fraction(board.id, board.last_crawled_at.isoformat())
    return board.last_crawled_at + timedelta(seconds=interval * (1 + jitter))


def is_due(board: JobBoard, now: datetime, schedule: CrawlSchedule = DEFAULT_SCHEDULE) -> bool:
    """Whether an enabled board may be crawled at `now`."""
    return board.enabled and next_crawl_at(board, schedule) <= now


# --- One crawl ---------------------------------------------------------------------


@dataclass(frozen=True)
class SeenPosting:
    """What the last crawl of a board knew about one posting it listed.

    `version` is the provider's own change marker for the posting -- its
    `updated_at` where the board reports one (Greenhouse), else a digest of
    the posting's list entry (`version_of`) -- and is what an adapter compares
    to decide whether the posting needs fetching again. `content_hash` is the
    stored row's `NormalizedPosting.content_hash`.
    """

    version: str | None = None
    content_hash: str | None = None


@dataclass(frozen=True)
class KnownPostings:
    """A board's seen-set, handed to the adapter so it fetches only what is new or changed.

    `etag` / `last_modified` are the validators the board's list answered
    with last time, sent back as `If-None-Match` / `If-Modified-Since`.
    `seen` maps each `source_job_id` the board listed to what was known of it.
    The worker keeps it in Redis (`apps.worker.discovery_state.SeenSets`),
    mirrored on the Postgres rows (`job_postings.source_version` and
    `.content_hash`, `job_boards.etag` and `.last_modified`), which rebuild
    it whenever Redis has nothing.
    """

    etag: str | None = None
    last_modified: str | None = None
    seen: Mapping[str, SeenPosting] = field(default_factory=dict)

    def version(self, source_job_id: str) -> str | None:
        """The version last seen for `source_job_id`, or `None` if it is new."""
        known = self.seen.get(source_job_id)
        return known.version if known else None

    def to_json(self) -> dict[str, Any]:
        """Plain data, for the tool gateway and for Redis."""
        return {
            "etag": self.etag,
            "last_modified": self.last_modified,
            "seen": {
                key: {"v": item.version, "h": item.content_hash} for key, item in self.seen.items()
            },
        }

    @classmethod
    def from_json(cls, data: Any) -> "KnownPostings":
        """The inverse of `to_json`; anything malformed reads as nothing known."""
        if not isinstance(data, Mapping):
            return cls()
        seen: dict[str, SeenPosting] = {}
        raw_seen = data.get("seen")
        if isinstance(raw_seen, Mapping):
            for key, item in raw_seen.items():
                if isinstance(item, Mapping):
                    seen[str(key)] = SeenPosting(
                        version=_text(item.get("v")), content_hash=_text(item.get("h"))
                    )
        return cls(
            etag=_text(data.get("etag")),
            last_modified=_text(data.get("last_modified")),
            seen=seen,
        )


@dataclass(frozen=True)
class BoardListing:
    """What one read of one board found.

    `status` is `OK` with the board's postings, or `NOT_FOUND` when the
    provider says there is no such board (no postings). A board that could
    not be read raises instead. `posting_count` is the board's own total when
    the provider reports one; a Workday listing is a set of searches and has
    none.

    Read incrementally (`BoardLister.list_board` given a `KnownPostings`):

    - `postings` holds only what is new or changed, with its full content:
      nothing else needs fetching, normalizing or writing.
    - `listed` maps *every* `source_job_id` the board listed to its version:
      what moves `last_seen_at` and keeps a posting open. A `None` version is
      a posting listed but not fetched (its detail failed): seen, and fetched
      again next time.
    - `not_modified` is the board answering `304` to the conditional list
      request: everything is as it was, and `listed` is empty.
    - `complete` is False when the listing may leave postings out without
      their being gone: a Workday site is read through capped searches.
      Absence from an incomplete listing closes nothing; only `gone` -- known
      postings re-checked one by one and found taken down -- counts.
    - `etag` / `last_modified` are the list's validators, for next time.

    A listing built without `listed` lists exactly its `postings`.
    """

    status: CrawlStatus
    postings: tuple[RawPosting, ...] = ()
    posting_count: int | None = None
    listed: Mapping[str, str | None] = field(default_factory=dict)
    complete: bool = True
    gone: tuple[str, ...] = ()
    not_modified: bool = False
    etag: str | None = None
    last_modified: str | None = None

    def listed_versions(self) -> dict[str, str | None]:
        """Every `source_job_id` listed, with its version (see the class docstring)."""
        if self.listed:
            return dict(self.listed)
        found: dict[str, str | None] = {}
        for raw in self.postings:
            source_job_id = raw.payload.get("id")
            if isinstance(source_job_id, str | int) and not isinstance(source_job_id, bool):
                found[str(source_job_id)] = None
        return found

    def to_json(self) -> dict[str, Any]:
        """Plain data, for the tool gateway's result."""
        return {
            "status": self.status.value,
            "posting_count": self.posting_count,
            "postings": [raw.model_dump(mode="json") for raw in self.postings],
            "listed": dict(self.listed),
            "complete": self.complete,
            "gone": list(self.gone),
            "not_modified": self.not_modified,
            "etag": self.etag,
            "last_modified": self.last_modified,
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> "BoardListing":
        """The inverse of `to_json`."""
        listed = data.get("listed")
        return cls(
            status=CrawlStatus(data.get("status", CrawlStatus.OK.value)),
            postings=tuple(RawPosting.model_validate(raw) for raw in data.get("postings") or ()),
            posting_count=data.get("posting_count"),
            listed=(
                {str(key): _text(value) for key, value in listed.items()}
                if isinstance(listed, Mapping)
                else {}
            ),
            complete=bool(data.get("complete", True)),
            gone=tuple(str(item) for item in data.get("gone") or ()),
            not_modified=bool(data.get("not_modified", False)),
            etag=_text(data.get("etag")),
            last_modified=_text(data.get("last_modified")),
        )


def version_of(entry: Any) -> str:
    """A list entry's version when the provider gives no `updated_at`: a digest of the entry.

    Canonical JSON, so key order does not change it: any change to what the
    board lists for the posting is a new version, and an unchanged entry
    never is.
    """
    encoded = json.dumps(entry, sort_keys=True, default=repr).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:32]


class BoardLister(Protocol):
    """Reads every posting one board lists, unfiltered. Read-only.

    Raises (`ProviderUnavailable`, a tool failure) when the board could not
    be read; that is a failed crawl, and the board backs off.
    """

    async def list_board(
        self,
        board: JobBoard,
        *,
        queries: Sequence[str] = (),
        known: KnownPostings | None = None,
    ) -> BoardListing:
        """List `board`. `queries` are the search texts for a board that needs them
        (Workday); `known` is its seen-set, so only new or changed postings are fetched."""
        ...


# --- Posting lifecycle ---------------------------------------------------------------

#: Consecutive successful crawls a posting must be missing from before it is
#: closed. One missing listing can be a board's blip; a failed crawl never
#: counts.
CLOSE_AFTER_MISSED_CRAWLS = 2


class PostingEventType(str, Enum):
    """Outbox events the catalog stages as postings come, change and go.

    Staged through `stage_event` in the transaction that writes the row, so
    the match consumer and the Redis broker receive them like any other
    event. Payloads are pointers: the posting's id, identity, content version
    and cross-post key, never its text.
    """

    #: A posting the catalog had never stored.
    DISCOVERED = "posting.discovered"
    #: A stored posting's content changed; its content version was bumped.
    CHANGED = "posting.changed"
    #: Missing from `CLOSE_AFTER_MISSED_CRAWLS` successful crawls of its board in a row.
    CLOSED = "posting.closed"
    #: A closed posting listed again.
    REOPENED = "posting.reopened"


class HostPacer(Protocol):
    """Spaces requests to one host, across every crawl and every worker.

    `interval` is the caller's own pacing (0.5 s, or 1 s for Workday); an
    implementation may hold a host to a slower configured pace, never a
    faster one. `defer` is a host's `Retry-After`: nothing goes to that host
    until it has passed.
    """

    async def acquire(self, host: str, interval: float) -> None:
        """Wait until a request to `host` may start, and take that slot."""
        ...

    async def defer(self, host: str, seconds: float) -> None:
        """Hold every request to `host` back for at least `seconds` from now."""
        ...


def host_interval(host: str, interval: float, overrides: Mapping[str, float]) -> float:
    """The spacing a host is held to: the caller's, or a configured slower one."""
    return max(interval, float(overrides.get(host.lower(), 0.0)))


# --- Reading the catalog -------------------------------------------------------------


def matches_profile(payload: Mapping[str, Any], profile: SearchProfile) -> bool:
    """True when a posting names one of the profile's roles or keywords.

    A coarse recall filter: precision is `hard_filter` and the scorer's job.
    Still, coarse is not sloppy:

    - Terms match whole words, through the skills vocabulary's aliases
      (`personalos.domain.skills`): "ml" does not match "html", "go" does not
      match "good", and "SRE" matches "site reliability".
    - A target role also matches a title that differs from it only in level
      or qualifiers: "Backend Engineer" matches "Sr. Backend Engineer II,
      Payments".
    - A posting naming any of `excluded_keywords` never matches.

    A profile with no roles or keywords matches everything not excluded.
    """
    title = _text(payload.get("title")) or ""
    description = _text(payload.get("description")) or ""
    haystack = fold_text(f"{title}\n{description}")
    if any(term.strip() and mentions(haystack, term) for term in profile.excluded_keywords):
        return False
    roles = [role for role in profile.target_roles if role.strip()]
    keywords = [keyword for keyword in profile.keywords if keyword.strip()]
    if not roles and not keywords:
        return True
    if any(title_matches_role(title, role) for role in roles):
        return True
    return any(mentions(haystack, term) for term in (*roles, *keywords))


def _text(value: Any) -> str | None:
    return value if isinstance(value, str) and value.strip() else None


__all__ = [
    "DEFAULT_CRAWL_CONCURRENCY",
    "DEFAULT_CRAWL_LEASE_SECONDS",
    "DEFAULT_INITIAL_SPREAD_SECONDS",
    "DEFAULT_JITTER_FRACTION",
    "DEFAULT_MAX_BACKOFF_SECONDS",
    "DEFAULT_MAX_POSTINGS_PER_BOARD",
    "DEFAULT_SCHEDULE",
    "DEFAULT_POSTING_WINDOW_DAYS",
    "DEFAULT_SWEEP_SECONDS",
    "CLOSE_AFTER_MISSED_CRAWLS",
    "BoardLister",
    "BoardListing",
    "CrawlSchedule",
    "HostPacer",
    "KnownPostings",
    "PostingEventType",
    "SeenPosting",
    "version_of",
    "effective_interval_seconds",
    "host_interval",
    "is_due",
    "matches_profile",
    "next_crawl_at",
    "stable_fraction",
]
