"""The background crawl's working state: its queue, board locks and per-host pacing.

Two implementations of each, chosen by `DISCOVERY_STATE` (`build_discovery_state`):

- **Redis**, shared by every worker, under its own key prefix (default
  `{personalos:discovery}`) on the event broker's instance -- authenticated,
  internal-only and append-only, as the N4 broker profile runs it:

  - `<prefix>:queue` -- a sorted set of board ids scored by when each is due
    (ms since the epoch): the same pattern as the event transport's
    `delayed` set. A Lua script pops the earliest due id atomically, so two
    workers never pop the same entry.
  - `<prefix>:lock:<board_id>` -- `SET NX PX`: held by the one crawl reading
    that board, released by a compare-and-delete script so a crawl whose
    lock lapsed cannot release the next holder's.
  - `<prefix>:pace:<host>` -- a token bucket per host, refilled at one token
    per interval and run in Lua on the server's clock, so every worker
    draws from the same bucket whatever its own clock says. A host's
    `Retry-After` is a `hold` on the same hash.
  - `<prefix>:seen:<board_id>` -- the board's seen-set: a hash of
    `source_job_id` to the version and content hash the last crawl saw,
    and `<prefix>:validators:<board_id>`, its list's `ETag` and
    `Last-Modified`. What lets a crawl fetch only what is new or changed.
    Mirrored on the Postgres rows, which rebuild it when it is missing.

- **In process**, when there is no Redis: the same three behaviours over
  dicts, for one worker process (or several crawl loops inside one).

The in-process fallback keeps no seen-set: each crawl reads it from its
Postgres mirror (`SqlPostingCatalog.known`), which is what Redis saves.

**Nothing here is the source of truth.** Postgres is: the sweep recomputes
what is due from `job_boards` every minute, and a crawl claims its board in
Postgres (`SqlJobBoardStore.claim_crawl`) after taking the lock here, so even
two worker processes on in-process state never read one board at once.
Flushing Redis, or restarting on the in-process fallback, loses only what was
queued; the next sweep queues it again, and nothing is crawled before it is
due.
"""

import asyncio
import json
import math
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Protocol
from uuid import uuid4

from personalos.domain.discovery import HostPacer, KnownPostings, SeenPosting, host_interval

_EPOCH = datetime(1970, 1, 1)

#: Every key this state writes starts with this; the braces keep them in one slot.
DEFAULT_PREFIX = "{personalos:discovery}"
#: Tokens a host's bucket holds: 1 is strict spacing, one request per interval.
DEFAULT_BURST = 1
#: How long a board's seen-set outlives its last crawl. Longer than any
#: crawl interval; a board removed from the registry is forgotten after it.
DEFAULT_SEEN_TTL_SECONDS = 14 * 24 * 3600


def _ms(when: datetime) -> int:
    return int((when - _EPOCH).total_seconds() * 1000)


def _from_ms(ms: float) -> datetime:
    return _EPOCH + timedelta(milliseconds=ms)


class CrawlQueue(Protocol):
    """Boards waiting to be crawled, each with the time it is due."""

    async def schedule(self, board_id: int, due_at: datetime) -> None:
        """Queue `board_id` (or move it) to come due at `due_at`."""
        ...

    async def pop_due(self, now: datetime) -> int | None:
        """Take the earliest board due by `now` off the queue, or `None`."""
        ...

    async def next_due(self) -> datetime | None:
        """When the earliest queued board comes due, or `None` if the queue is empty."""
        ...

    async def size(self) -> int:
        """How many boards are queued."""
        ...


class BoardLock(Protocol):
    """Keeps one board to one crawl at a time."""

    async def acquire(self, board_id: int, ttl_seconds: float) -> str | None:
        """A token if this caller now holds the board, else `None`. Lapses after `ttl_seconds`."""
        ...

    async def release(self, board_id: int, token: str) -> None:
        """Let go of the board, if `token` still holds it."""
        ...


class SeenSets(Protocol):
    """Each board's seen-set, between crawls (`personalos.domain.discovery.KnownPostings`)."""

    async def load(self, board_id: int) -> KnownPostings | None:
        """The board's seen-set, or `None` when none is kept (read Postgres instead)."""
        ...

    async def save(self, board_id: int, known: KnownPostings) -> None:
        """Replace the board's seen-set with `known`."""
        ...

    async def forget(self, board_id: int) -> None:
        """Drop the board's seen-set, so the next crawl rebuilds it from Postgres."""
        ...


@dataclass(frozen=True)
class DiscoveryState:
    """The pieces a crawl needs, from one backend."""

    queue: CrawlQueue
    lock: BoardLock
    pacer: HostPacer
    #: "redis" or "memory", for the startup log.
    kind: str
    #: Where seen-sets are kept between crawls; `None` reads them from Postgres.
    seen: SeenSets | None = None


# --- In process --------------------------------------------------------------------


class LocalCrawlQueue:
    """`CrawlQueue` over a dict, for one process."""

    def __init__(self) -> None:
        self._due: dict[int, datetime] = {}
        self._guard = threading.Lock()

    async def schedule(self, board_id: int, due_at: datetime) -> None:
        with self._guard:
            self._due[board_id] = due_at

    async def pop_due(self, now: datetime) -> int | None:
        with self._guard:
            if not self._due:
                return None
            board_id, due_at = min(self._due.items(), key=lambda item: (item[1], item[0]))
            if due_at > now:
                return None
            del self._due[board_id]
            return board_id

    async def next_due(self) -> datetime | None:
        with self._guard:
            return min(self._due.values(), default=None)

    async def size(self) -> int:
        with self._guard:
            return len(self._due)


class LocalBoardLock:
    """`BoardLock` over a dict, for one process."""

    def __init__(self, *, clock: Callable[[], float] = time.monotonic) -> None:
        self._held: dict[int, tuple[str, float]] = {}
        self._guard = threading.Lock()
        self._clock = clock

    async def acquire(self, board_id: int, ttl_seconds: float) -> str | None:
        with self._guard:
            now = self._clock()
            held = self._held.get(board_id)
            if held is not None and held[1] > now:
                return None
            token = uuid4().hex
            self._held[board_id] = (token, now + ttl_seconds)
            return token

    async def release(self, board_id: int, token: str) -> None:
        with self._guard:
            held = self._held.get(board_id)
            if held is not None and held[0] == token:
                del self._held[board_id]


class LocalHostPacer:
    """`HostPacer` as a token bucket per host, for one process."""

    def __init__(
        self,
        *,
        overrides: Mapping[str, float] | None = None,
        burst: int = DEFAULT_BURST,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Any] = asyncio.sleep,
    ) -> None:
        if burst < 1:
            raise ValueError("burst must be at least 1")
        self.overrides = {host.lower(): float(value) for host, value in (overrides or {}).items()}
        self.burst = burst
        self._clock = clock
        self._sleep = sleep
        #: host -> (tokens, last refill, held until)
        self._buckets: dict[str, tuple[float, float, float]] = {}
        self._guard = threading.Lock()

    async def acquire(self, host: str, interval: float) -> None:
        spacing = host_interval(host, interval, self.overrides)
        if spacing <= 0:
            return
        while True:
            wait = self._take(host.lower(), spacing)
            if wait <= 0:
                return
            await self._sleep(wait)

    async def defer(self, host: str, seconds: float) -> None:
        with self._guard:
            key = host.lower()
            now = self._clock()
            tokens, refilled, held = self._buckets.get(key, (float(self.burst), now, 0.0))
            self._buckets[key] = (tokens, refilled, max(held, now + seconds))

    def _take(self, host: str, spacing: float) -> float:
        """Take a token and return 0, or return how long until one is due."""
        with self._guard:
            now = self._clock()
            tokens, refilled, held = self._buckets.get(host, (float(self.burst), now, 0.0))
            if held > now:
                return held - now
            tokens = min(float(self.burst), tokens + max(0.0, now - refilled) / spacing)
            if tokens >= 1:
                self._buckets[host] = (tokens - 1, now, held)
                return 0.0
            self._buckets[host] = (tokens, now, held)
            return (1 - tokens) * spacing


# --- Redis -------------------------------------------------------------------------

# KEYS[1]: the queue. ARGV[1]: now (ms). Returns the popped board id, or false.
_POP_DUE = """
local due = redis.call('ZRANGEBYSCORE', KEYS[1], '-inf', ARGV[1], 'LIMIT', 0, 1)
if #due == 0 then return false end
redis.call('ZREM', KEYS[1], due[1])
return due[1]
"""

# KEYS[1]: the lock. ARGV[1]: the holder's token. Deletes only its own lock.
_RELEASE = """
if redis.call('GET', KEYS[1]) == ARGV[1] then return redis.call('DEL', KEYS[1]) end
return 0
"""

# Shared by both bucket scripts: the server's clock, in ms.
_NOW = """
local t = redis.call('TIME')
local now = tonumber(t[1]) * 1000 + math.floor(tonumber(t[2]) / 1000)
"""

# KEYS[1]: the host's bucket. ARGV[1]: spacing (ms), ARGV[2]: burst.
# Returns 0 when a token was taken, else how many ms until one is due.
_TAKE = _NOW + """
local spacing = tonumber(ARGV[1])
local burst = tonumber(ARGV[2])
local f = redis.call('HMGET', KEYS[1], 'tokens', 'ts', 'hold')
local hold = tonumber(f[3]) or 0
if hold > now then return hold - now end
local tokens = tonumber(f[1])
local ts = tonumber(f[2])
if tokens == nil or ts == nil then
  tokens = burst
  ts = now
end
local elapsed = now - ts
if elapsed < 0 then elapsed = 0 end
tokens = math.min(burst, tokens + elapsed / spacing)
local wait = 0
if tokens >= 1 then
  tokens = tokens - 1
else
  wait = math.ceil((1 - tokens) * spacing)
end
redis.call('HSET', KEYS[1], 'tokens', tostring(tokens), 'ts', tostring(now))
redis.call('PEXPIRE', KEYS[1], math.max(spacing * burst, hold - now) + 60000)
return wait
"""

# KEYS[1]: the host's bucket. ARGV[1]: how long to hold the host (ms).
_HOLD = _NOW + """
local until_ms = now + tonumber(ARGV[1])
local hold = tonumber(redis.call('HGET', KEYS[1], 'hold')) or 0
if until_ms > hold then
  redis.call('HSET', KEYS[1], 'hold', tostring(until_ms))
  hold = until_ms
end
local ttl = redis.call('PTTL', KEYS[1])
if ttl < (hold - now) + 60000 then redis.call('PEXPIRE', KEYS[1], (hold - now) + 60000) end
return hold
"""


class _RedisBacked:
    """Runs the synchronous `redis` client's calls off the event loop."""

    def __init__(self, client: Any, prefix: str):
        if not prefix:
            raise ValueError("a discovery key prefix is required")
        self.client = client
        self.prefix = prefix

    async def _call(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        return await asyncio.to_thread(fn, *args, **kwargs)


class RedisCrawlQueue(_RedisBacked):
    """`CrawlQueue` as a sorted set scored by due time."""

    def __init__(self, client: Any, prefix: str = DEFAULT_PREFIX):
        super().__init__(client, prefix)
        self.key = f"{prefix}:queue"
        self._pop = client.register_script(_POP_DUE)

    async def schedule(self, board_id: int, due_at: datetime) -> None:
        await self._call(self.client.zadd, self.key, {str(board_id): _ms(due_at)})

    async def pop_due(self, now: datetime) -> int | None:
        popped = await self._call(self._pop, keys=[self.key], args=[_ms(now)])
        return int(popped) if popped is not None else None

    async def next_due(self) -> datetime | None:
        first = await self._call(self.client.zrange, self.key, 0, 0, withscores=True)
        return _from_ms(first[0][1]) if first else None

    async def size(self) -> int:
        return int(await self._call(self.client.zcard, self.key))


class RedisBoardLock(_RedisBacked):
    """`BoardLock` as `SET NX PX`, released only by its holder."""

    def __init__(self, client: Any, prefix: str = DEFAULT_PREFIX):
        super().__init__(client, prefix)
        self._release = client.register_script(_RELEASE)

    def _key(self, board_id: int) -> str:
        return f"{self.prefix}:lock:{board_id}"

    async def acquire(self, board_id: int, ttl_seconds: float) -> str | None:
        token = uuid4().hex
        ttl_ms = max(1, int(ttl_seconds * 1000))
        taken = await self._call(self.client.set, self._key(board_id), token, nx=True, px=ttl_ms)
        return token if taken else None

    async def release(self, board_id: int, token: str) -> None:
        await self._call(self._release, keys=[self._key(board_id)], args=[token])


class RedisHostPacer(_RedisBacked):
    """`HostPacer` as a token bucket per host, in Lua on the server's clock."""

    def __init__(
        self,
        client: Any,
        prefix: str = DEFAULT_PREFIX,
        *,
        overrides: Mapping[str, float] | None = None,
        burst: int = DEFAULT_BURST,
        sleep: Callable[[float], Any] = asyncio.sleep,
    ):
        super().__init__(client, prefix)
        if burst < 1:
            raise ValueError("burst must be at least 1")
        self.overrides = {host.lower(): float(value) for host, value in (overrides or {}).items()}
        self.burst = burst
        self._sleep = sleep
        self._take = client.register_script(_TAKE)
        self._hold = client.register_script(_HOLD)

    def _key(self, host: str) -> str:
        return f"{self.prefix}:pace:{host.lower()}"

    async def acquire(self, host: str, interval: float) -> None:
        spacing_ms = math.ceil(host_interval(host, interval, self.overrides) * 1000)
        if spacing_ms <= 0:
            return
        while True:
            wait_ms = int(
                await self._call(self._take, keys=[self._key(host)], args=[spacing_ms, self.burst])
            )
            if wait_ms <= 0:
                return
            await self._sleep(wait_ms / 1000)

    async def defer(self, host: str, seconds: float) -> None:
        hold_ms = max(0, math.ceil(seconds * 1000))
        await self._call(self._hold, keys=[self._key(host)], args=[hold_ms])


class RedisSeenSets(_RedisBacked):
    """`SeenSets` as a hash per board plus its validators, replaced whole on each save."""

    def __init__(
        self,
        client: Any,
        prefix: str = DEFAULT_PREFIX,
        *,
        ttl_seconds: int = DEFAULT_SEEN_TTL_SECONDS,
    ):
        super().__init__(client, prefix)
        self.ttl_seconds = ttl_seconds

    def _keys(self, board_id: int) -> tuple[str, str]:
        return f"{self.prefix}:seen:{board_id}", f"{self.prefix}:validators:{board_id}"

    async def load(self, board_id: int) -> KnownPostings | None:
        known: KnownPostings | None = await self._call(self._load, board_id)
        return known

    def _load(self, board_id: int) -> KnownPostings | None:
        seen_key, validators_key = self._keys(board_id)
        pipe = self.client.pipeline(transaction=False)
        pipe.hgetall(seen_key)
        pipe.get(validators_key)
        entries, validators = pipe.execute()
        if not entries and validators is None:
            return None
        seen: dict[str, SeenPosting] = {}
        for field_name, value in (entries or {}).items():
            try:
                item = json.loads(_text(value))
            except ValueError:
                continue
            if isinstance(item, dict):
                seen[_text(field_name)] = SeenPosting(
                    version=item.get("v") if isinstance(item.get("v"), str) else None,
                    content_hash=item.get("h") if isinstance(item.get("h"), str) else None,
                )
        meta: dict[str, Any] = {}
        if validators is not None:
            try:
                loaded = json.loads(_text(validators))
            except ValueError:
                loaded = {}
            meta = loaded if isinstance(loaded, dict) else {}
        return KnownPostings(
            etag=meta.get("etag") if isinstance(meta.get("etag"), str) else None,
            last_modified=(
                meta.get("last_modified") if isinstance(meta.get("last_modified"), str) else None
            ),
            seen=seen,
        )

    async def save(self, board_id: int, known: KnownPostings) -> None:
        await self._call(self._save, board_id, known)

    def _save(self, board_id: int, known: KnownPostings) -> None:
        seen_key, validators_key = self._keys(board_id)
        pipe = self.client.pipeline(transaction=True)
        pipe.delete(seen_key)
        if known.seen:
            pipe.hset(
                seen_key,
                mapping={
                    key: json.dumps({"v": item.version, "h": item.content_hash})
                    for key, item in known.seen.items()
                },
            )
            pipe.expire(seen_key, self.ttl_seconds)
        pipe.set(
            validators_key,
            json.dumps({"etag": known.etag, "last_modified": known.last_modified}),
            ex=self.ttl_seconds,
        )
        pipe.execute()

    async def forget(self, board_id: int) -> None:
        await self._call(self.client.delete, *self._keys(board_id))


def _text(value: Any) -> str:
    return value.decode() if isinstance(value, bytes) else str(value)


def local_discovery_state(
    *, overrides: Mapping[str, float] | None = None, burst: int = DEFAULT_BURST
) -> DiscoveryState:
    """In-process queue, locks and pacing."""
    return DiscoveryState(
        queue=LocalCrawlQueue(),
        lock=LocalBoardLock(),
        pacer=LocalHostPacer(overrides=overrides, burst=burst),
        kind="memory",
    )


def redis_discovery_state(
    client: Any,
    prefix: str = DEFAULT_PREFIX,
    *,
    overrides: Mapping[str, float] | None = None,
    burst: int = DEFAULT_BURST,
) -> DiscoveryState:
    """Queue, locks and pacing on `client`, under `prefix`, shared by every worker."""
    return DiscoveryState(
        queue=RedisCrawlQueue(client, prefix),
        lock=RedisBoardLock(client, prefix),
        pacer=RedisHostPacer(client, prefix, overrides=overrides, burst=burst),
        kind="redis",
        seen=RedisSeenSets(client, prefix),
    )


__all__ = [
    "DEFAULT_BURST",
    "DEFAULT_SEEN_TTL_SECONDS",
    "DEFAULT_PREFIX",
    "BoardLock",
    "CrawlQueue",
    "DiscoveryState",
    "LocalBoardLock",
    "LocalCrawlQueue",
    "LocalHostPacer",
    "RedisBoardLock",
    "RedisCrawlQueue",
    "RedisHostPacer",
    "RedisSeenSets",
    "SeenSets",
    "local_discovery_state",
    "redis_discovery_state",
]
