"""Background job discovery: the sweep, the crawl loop, its working state, and the store read.

The acceptance criteria of the DiscoverySweep issue, each run twice -- once on
Redis (`tests.support.redis_broker`: a real `redis-server` when one is
installed, else `fakeredis`) and once on the in-process fallback:

- 100 boards, two workers: every board is crawled on schedule, none is
  crawled twice at once, and no host is asked faster than its pace.
- A crawl that dies after listing a board and before recording it replays
  without duplicating a posting.
- A failing board counts its failures and backs off, and the other boards
  are crawled regardless.

And, once each: a Job Search run reads the stored postings and calls no
board; and nothing discovery does reaches an action without an approval.

The boards answer from an `httpx.MockTransport`, through the real adapters'
listing code, `ProviderHttp`, and the tool gateway's `job_providers.crawl_board`.
"""

import ast
import asyncio
import time
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

import httpx
import pytest
from sqlalchemy import create_engine, func
from sqlalchemy.orm import sessionmaker

from apps.worker.discovery import CRAWLED, FAILED, NOT_DUE, CrawlLoop, DiscoverySweep
from apps.worker.discovery_state import (
    LocalHostPacer,
    local_discovery_state,
    redis_discovery_state,
)
from personalos.bootstrap import build_board_lister
from personalos.domain.discovery import (
    BoardListing,
    CrawlSchedule,
    effective_interval_seconds,
    matches_profile,
    next_crawl_at,
)
from personalos.domain.job_boards import BoardProvider, CrawlStatus, JobBoard
from personalos.domain.job_search import ActionKind, RawPosting
from personalos.graphs.job_search import DictPostingNormalizer, JobSearchGraph
from personalos.persistence.job_boards import SqlJobBoardStore
from personalos.persistence.job_postings import SqlPostingCatalog, SqlPostingStore
from personalos.persistence.models import (
    ApplicationModel,
    ApprovalModel,
    Base,
    JobBoardModel,
    JobPostingModel,
    OutboxEventModel,
    ToolExecutionModel,
    WorkflowModel,
)
from personalos.providers.base import ProviderUnavailable
from personalos.providers.crawl import ProviderBoardLister
from personalos.providers.http import ProviderHttp
from personalos.providers.invoker import CRAWL_BOARD_TOOL
from tests.fixtures import job_search_fakes as fakes
from tests.support.redis_broker import drop_prefix, redis_broker, unique_prefix

T0 = datetime(2026, 12, 3, 9, 0)
INTERVAL = 6 * 3600
#: Every board due the moment it is added, so a test does not wait for the spread.
SCHEDULE = CrawlSchedule(jitter_fraction=0.1, initial_spread_seconds=0)
#: Past the longest jittered interval: every board crawled at T0 is due again.
AFTER_ONE_INTERVAL = timedelta(seconds=INTERVAL * 1.11)
#: Seconds between requests to one host. Short, so the suite is quick.
PACE = 0.04
#: How much earlier than PACE a request may be *seen* to start: the grant and
#: the request are a thread hop apart. A run with no pacing at all puts
#: requests to one host ~0 s apart, far below this.
PACE_SLACK = 0.015
LEASE_SECONDS = 60.0


class Clock:
    """A `datetime` clock a test moves by hand, shared by every worker."""

    def __init__(self, now: datetime = T0):
        self.now = now

    def __call__(self) -> datetime:
        return self.now


@pytest.fixture
def factory(tmp_path: Path) -> sessionmaker:
    engine = create_engine(f"sqlite:///{tmp_path / 'discovery.db'}", connect_args={"timeout": 30})
    Base.metadata.create_all(engine)
    return sessionmaker(autocommit=False, autoflush=False, bind=engine)


@pytest.fixture(params=["memory", "redis"])
def state_backend(request):
    """Builds each worker's working state: one shared in-process state, or Redis per worker."""
    if request.param == "memory":
        shared = local_discovery_state()
        yield lambda: shared
        return
    broker = redis_broker()
    broker.ensure_up()
    prefix = unique_prefix()
    clients = []

    def build():
        client = broker.client()
        clients.append(client)
        return redis_discovery_state(client, prefix)

    yield build
    if clients:
        drop_prefix(clients[0], prefix)


# --- Fake boards ---------------------------------------------------------------------

_PATHS = {
    "boards-api.greenhouse.io": "/v1/boards/",
    "api.lever.co": "/v0/postings/",
    "api.ashbyhq.com": "/posting-api/job-board/",
}


class Boards:
    """Answers Greenhouse, Lever and Ashby list requests, and watches how it is asked.

    Records each request's start per host, how often each board was read, and
    any board read while another read of it was still in flight.
    """

    def __init__(self, *, latency: float = 0.005, postings_per_board: int = 2):
        self.latency = latency
        self.postings_per_board = postings_per_board
        self.starts: dict[str, list[float]] = defaultdict(list)
        self.reads: Counter[str] = Counter()
        self.in_flight: set[str] = set()
        self.overlaps: list[str] = []

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        host = request.url.host
        token = request.url.path.removeprefix(_PATHS[host]).removesuffix("/jobs")
        key = f"{host}/{token}"
        self.starts[host].append(time.monotonic())
        self.reads[key] += 1
        if key in self.in_flight:
            self.overlaps.append(key)
        self.in_flight.add(key)
        try:
            await asyncio.sleep(self.latency)
        finally:
            self.in_flight.discard(key)
        return httpx.Response(200, json=self._body(host, token))

    def _body(self, host: str, token: str):
        jobs = range(self.postings_per_board)
        title = "Backend Engineer"
        text = "<p>Python and Postgres, on call for {token} #{k}</p>"
        if host == "boards-api.greenhouse.io":
            return {
                "jobs": [
                    {
                        "id": 1000 + k,
                        "title": f"{title} {k}",
                        "absolute_url": f"https://boards.greenhouse.io/{token}/jobs/{1000 + k}",
                        "content": text.format(token=token, k=k),
                        "location": {"name": "Remote"},
                    }
                    for k in jobs
                ]
            }
        if host == "api.lever.co":
            return [
                {
                    "id": str(uuid5(NAMESPACE_URL, f"{token}/{k}")),
                    "text": f"{title} {k}",
                    "hostedUrl": f"https://jobs.lever.co/{token}/{k}",
                    "categories": {"location": "Remote"},
                    "description": text.format(token=token, k=k),
                }
                for k in jobs
            ]
        return {
            "jobs": [
                {
                    "id": str(uuid5(NAMESPACE_URL, f"{token}/{k}")),
                    "title": f"{title} {k}",
                    "jobUrl": f"https://jobs.ashbyhq.com/{token}/{k}",
                    "location": "Remote",
                    "descriptionHtml": text.format(token=token, k=k),
                    "isListed": True,
                }
                for k in jobs
            ]
        }

    def assert_paced(self, since: float, until: float, interval: float = PACE) -> None:
        """Each host was asked no faster than once per `interval` from `since` to `until`.

        Checked as "the n-th request to a host came at least n intervals after
        `since`", not as a minimum gap between two requests. The pacer spaces
        its *grants*; a request is seen here a little after its grant, and that
        delay varies: a worker whose event loop stalls (its database writes
        run on the loop, while the Redis pacer grants on a thread) sends two
        requests whose grants were a full interval apart within a millisecond
        of each other. Arrivals are only ever later than grants, so this bound
        holds however they bunch -- and a run without pacing, every request to
        a host ~0 s after `since`, still fails it at the second request.
        """
        for host, starts in self.starts.items():
            window = sorted(start for start in starts if since <= start < until)
            for n, start in enumerate(window):
                assert start - since >= n * interval - PACE_SLACK, (
                    f"{host} was asked {n + 1} times within {start - since:.4f}s; "
                    f"its pace is {interval}s"
                )


_ROTATION = (BoardProvider.GREENHOUSE, BoardProvider.LEVER, BoardProvider.ASHBY)


def add_boards(store: SqlJobBoardStore, count: int) -> list[JobBoard]:
    """`count` boards across three providers (three hosts), all added at the store's clock."""
    return [
        store.create(
            provider=_ROTATION[i % len(_ROTATION)],
            token=f"co{i:03d}",
            company=f"Company {i:03d}",
            added_by="test",
            crawl_interval_seconds=INTERVAL,
        )
        for i in range(count)
    ]


class Worker:
    """One worker's discovery: its own sweep, crawl loop, lister and HTTP client."""

    def __init__(self, factory, state, boards: Boards, clock: Clock, *, concurrency=4, lister=None):
        self.store = SqlJobBoardStore(factory, clock=clock)
        client = httpx.AsyncClient(transport=httpx.MockTransport(boards))
        adapters = ProviderBoardLister(
            state.pacer, client=client, intervals=dict.fromkeys(BoardProvider, PACE)
        )
        # Through the gateway, as the worker reads boards: every crawl is a
        # policy-checked `job_providers.crawl_board`.
        self.lister = lister(adapters) if lister else build_board_lister(lister=adapters)
        self.sweep = DiscoverySweep(self.store, state.queue, schedule=SCHEDULE, clock=clock)
        self.loop = CrawlLoop(
            store=self.store,
            queue=state.queue,
            lock=state.lock,
            lister=self.lister,
            catalog=SqlPostingCatalog(factory, clock=clock),
            normalizer=DictPostingNormalizer(),
            schedule=SCHEDULE,
            concurrency=concurrency,
            lease_seconds=LEASE_SECONDS,
            idle_seconds=0.02,
            clock=clock,
        )


async def crawl_until(workers: list[Worker], done, *, timeout: float = 60.0) -> None:
    """Sweep once on every worker, run every crawl loop until `done()`, then stop them."""
    for worker in workers:
        await worker.sweep.sweep()
    stop = asyncio.Event()
    tasks = [asyncio.create_task(worker.loop.run(stop)) for worker in workers]
    deadline = time.monotonic() + timeout
    try:
        while not await asyncio.to_thread(done):
            assert time.monotonic() < deadline, "the crawl did not finish in time"
            await asyncio.sleep(0.05)
    finally:
        stop.set()
        await asyncio.gather(*tasks)


def crawled_at(factory, when: datetime) -> bool:
    session = factory()
    try:
        return not (
            session.query(JobBoardModel)
            .filter(
                (JobBoardModel.last_crawled_at.is_(None)) | (JobBoardModel.last_crawled_at < when)
            )
            .count()
        )
    finally:
        session.close()


def count(factory, model) -> int:
    session = factory()
    try:
        return session.query(func.count()).select_from(model).scalar()
    finally:
        session.close()


# --- 100 boards, two workers ---------------------------------------------------------


async def test_two_workers_crawl_every_board_on_schedule_once_at_a_time_and_at_each_hosts_pace(
    factory, state_backend
):
    clock = Clock()
    boards = Boards()
    added = add_boards(SqlJobBoardStore(factory, clock=clock), 100)
    workers = [Worker(factory, state_backend(), boards, clock) for _ in range(2)]

    # Every board is due at once: both workers crawl them all, between them.
    first_crawl = time.monotonic()
    await crawl_until(workers, lambda: crawled_at(factory, T0))
    first_done = time.monotonic()
    assert len(boards.reads) == 100 and set(boards.reads.values()) == {1}
    assert count(factory, JobPostingModel) == 200

    # Just short of one interval later, nothing is due: nothing is crawled.
    clock.now = T0 + timedelta(seconds=INTERVAL - 1)
    for worker in workers:
        await worker.sweep.sweep()
        assert await worker.loop.run_until_idle() == []
    assert set(boards.reads.values()) == {1}

    # Past the interval (and its jitter), every board is due again, exactly once.
    clock.now = T0 + AFTER_ONE_INTERVAL
    second_crawl = time.monotonic()
    await crawl_until(workers, lambda: crawled_at(factory, clock.now))
    assert set(boards.reads.values()) == {2}

    assert boards.overlaps == [], f"boards read twice at once: {boards.overlaps}"
    boards.assert_paced(first_crawl, first_done)
    boards.assert_paced(second_crawl, time.monotonic())
    states = {board.last_status for board in workers[0].store.boards()}
    assert states == {CrawlStatus.OK}
    # A second listing of the same postings is the same rows, not new ones.
    assert count(factory, JobPostingModel) == 200
    assert {board.posting_count for board in workers[0].store.boards()} == {2}
    assert len(added) == 100


async def test_without_shared_state_postgres_still_keeps_a_board_to_one_crawl(factory):
    """Two worker processes on the in-process fallback do not share a lock; the claim holds."""
    clock = Clock()
    # Both workers queue every board and pop them at the same moment; each
    # read is slow enough that the other worker tries the same board while
    # it is still in flight.
    boards = Boards(latency=0.2)
    add_boards(SqlJobBoardStore(factory, clock=clock), 6)
    workers = [Worker(factory, local_discovery_state(), boards, clock) for _ in range(2)]

    await crawl_until(workers, lambda: crawled_at(factory, T0))

    assert set(boards.reads.values()) == {1}
    assert boards.overlaps == []


# --- Crash and replay ----------------------------------------------------------------


class Crash(Exception):
    """The worker dying between writing the postings and recording the crawl."""


class CrashingStore(SqlJobBoardStore):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.armed = True

    def finish_crawl(self, *args, **kwargs):
        if self.armed:
            self.armed = False
            raise Crash()
        return super().finish_crawl(*args, **kwargs)


async def test_a_crawl_that_dies_before_recording_replays_without_duplicate_postings(
    factory, state_backend
):
    clock = Clock()
    boards = Boards(postings_per_board=3)
    (board,) = add_boards(SqlJobBoardStore(factory, clock=clock), 1)
    worker = Worker(factory, state_backend(), boards, clock)
    worker.loop.store = worker.sweep.store = CrashingStore(factory, clock=clock)

    await worker.sweep.sweep()
    with pytest.raises(Crash):
        await worker.loop.run_until_idle()

    # The postings were written; the board still says it was never crawled,
    # and it is claimed by a crawl that will never finish.
    assert count(factory, JobPostingModel) == 3
    session = factory()
    row = session.get(JobBoardModel, board.id)
    assert row.last_crawled_at is None and row.crawl_started_at == T0
    session.close()

    # Within the lease nobody may take it over.
    await worker.sweep.sweep()
    assert [outcome.outcome for outcome in await worker.loop.run_until_idle()] == [NOT_DUE]

    # After it, a fresh worker -- with fresh working state, as after a restart
    # -- crawls it again and lands on the same rows.
    clock.now = T0 + timedelta(seconds=LEASE_SECONDS + 1)
    replay = Worker(factory, state_backend(), boards, clock)
    await replay.sweep.sweep()
    (outcome,) = await replay.loop.run_until_idle()

    # The postings were already written: the replay lists them, fetches and
    # writes nothing, and creates no row.
    assert (outcome.outcome, outcome.listed, outcome.created) == (CRAWLED, 3, 0)
    assert count(factory, JobPostingModel) == 3
    recorded = replay.store.get(board.id)
    assert recorded.last_status is CrawlStatus.OK and recorded.last_crawled_at == clock.now
    assert recorded.posting_count == 3


async def test_lost_working_state_is_rebuilt_from_postgres(factory, state_backend):
    """Losing the queue costs a re-queue on the next sweep, and no early crawl."""
    clock = Clock()
    boards = Boards()
    add_boards(SqlJobBoardStore(factory, clock=clock), 6)
    worker = Worker(factory, state_backend(), boards, clock)
    await crawl_until([worker], lambda: crawled_at(factory, T0))

    clock.now = T0 + AFTER_ONE_INTERVAL
    fresh = Worker(factory, state_backend(), boards, clock)  # nothing queued
    assert await fresh.loop.run_until_idle() == []
    assert await fresh.sweep.sweep() == 6
    outcomes = await fresh.loop.run_until_idle()

    assert sorted(outcome.outcome for outcome in outcomes) == [CRAWLED] * 6
    assert set(boards.reads.values()) == {2}


# --- A failing board -----------------------------------------------------------------


class FailingFor:
    """A lister that cannot read the named boards."""

    def __init__(self, inner, failing: set[int]):
        self.inner = inner
        self.failing = failing

    async def list_board(self, board: JobBoard, *, queries=(), known=None) -> BoardListing:
        if board.id in self.failing:
            raise ProviderUnavailable(f"{board.token} answered HTTP 503")
        return await self.inner.list_board(board, queries=queries, known=known)


async def test_a_failing_board_counts_failures_and_backs_off_without_blocking_the_others(
    factory, state_backend
):
    clock = Clock()
    boards = Boards()
    added = add_boards(SqlJobBoardStore(factory, clock=clock), 8)
    failing = {added[0].id}
    # One crawl at a time, and the failing board is the first one popped: it
    # must not hold up the seven behind it.
    worker = Worker(
        factory,
        state_backend(),
        boards,
        clock,
        concurrency=1,
        lister=lambda adapters: FailingFor(adapters, failing),
    )
    store = worker.store

    await worker.sweep.sweep()
    outcomes = await worker.loop.run_until_idle()

    assert outcomes[0].board_id == added[0].id and outcomes[0].outcome == FAILED
    assert sorted(outcome.outcome for outcome in outcomes[1:]) == [CRAWLED] * 7
    bad = store.get(added[0].id)
    assert (bad.last_status, bad.consecutive_failures) == (CrawlStatus.FAILED, 1)
    assert all(store.get(board.id).last_status is CrawlStatus.OK for board in added[1:])

    # One interval on, the healthy boards are crawled again; the failing one
    # has backed off to two intervals and is left alone.
    clock.now = T0 + AFTER_ONE_INTERVAL
    await worker.sweep.sweep()
    outcomes = await worker.loop.run_until_idle()
    assert {outcome.board_id for outcome in outcomes} == {board.id for board in added[1:]}
    assert store.get(added[0].id).consecutive_failures == 1
    assert effective_interval_seconds(store.get(added[0].id), SCHEDULE) == 2 * INTERVAL

    # At two intervals it is tried again, fails again, and backs off to four.
    clock.now = T0 + timedelta(seconds=2 * INTERVAL * 1.11)
    await worker.sweep.sweep()
    outcomes = await worker.loop.run_until_idle()
    assert added[0].id in {outcome.board_id for outcome in outcomes}
    assert store.get(added[0].id).consecutive_failures == 2

    # Once it answers, its count resets and it is back on its own interval.
    failing.clear()
    clock.now = T0 + timedelta(seconds=(2 + 4) * INTERVAL * 1.11)
    await worker.sweep.sweep()
    await worker.loop.run_until_idle()
    recovered = store.get(added[0].id)
    assert (recovered.last_status, recovered.consecutive_failures) == (CrawlStatus.OK, 0)


# --- The schedule --------------------------------------------------------------------


def _board(**overrides) -> JobBoard:
    values = {
        "id": 7,
        "provider": BoardProvider.GREENHOUSE,
        "token": "acme",
        "company": "Acme",
        "enabled": True,
        "crawl_interval_seconds": INTERVAL,
        "added_by": "test",
        "created_at": T0,
        "updated_at": T0,
    }
    values.update(overrides)
    return JobBoard(**values)


def test_a_board_is_never_due_sooner_than_its_interval_and_its_jitter_is_stable():
    schedule = CrawlSchedule(jitter_fraction=0.1)
    dues = []
    for board_id in range(1, 200):
        board = _board(id=board_id, last_crawled_at=T0)
        due = next_crawl_at(board, schedule)
        assert due == next_crawl_at(board, schedule)  # every worker agrees
        assert T0 + timedelta(seconds=INTERVAL) <= due <= T0 + timedelta(seconds=INTERVAL * 1.1)
        dues.append(due)
    # Boards crawled together drift apart rather than firing together forever.
    assert len(set(dues)) > 150


def test_a_new_board_is_due_within_the_initial_spread():
    schedule = CrawlSchedule(initial_spread_seconds=300)
    for board_id in range(1, 50):
        due = next_crawl_at(_board(id=board_id), schedule)
        assert T0 <= due <= T0 + timedelta(seconds=300)


def test_failures_double_the_interval_up_to_the_cap_and_never_shorten_it():
    schedule = CrawlSchedule(max_backoff_seconds=24 * 3600)
    assert effective_interval_seconds(_board(), schedule) == INTERVAL
    assert effective_interval_seconds(_board(consecutive_failures=1), schedule) == 2 * INTERVAL
    assert effective_interval_seconds(_board(consecutive_failures=2), schedule) == 4 * INTERVAL
    assert effective_interval_seconds(_board(consecutive_failures=9), schedule) == 24 * 3600
    weekly = _board(crawl_interval_seconds=7 * 24 * 3600, consecutive_failures=3)
    assert effective_interval_seconds(weekly, schedule) == 7 * 24 * 3600


def test_a_disabled_board_is_never_claimed(factory):
    store = SqlJobBoardStore(factory, clock=Clock())
    (board,) = add_boards(store, 1)
    session = factory()
    session.get(JobBoardModel, board.id).enabled = False
    session.commit()
    session.close()

    assert store.claim_crawl(board.id, now=T0, schedule=SCHEDULE, lease_seconds=60) is None


# --- Pacing ----------------------------------------------------------------------------


async def test_a_retry_after_holds_the_whole_host_back_through_the_pacer():
    deferred: list[tuple[str, float]] = []

    class RecordingPacer:
        async def acquire(self, host, interval):
            return None

        async def defer(self, host, seconds):
            deferred.append((host, seconds))

    answers = iter(
        [httpx.Response(429, headers={"Retry-After": "2"}), httpx.Response(200, json=[])]
    )
    http = ProviderHttp(
        "lever",
        client=httpx.AsyncClient(transport=httpx.MockTransport(lambda request: next(answers))),
        pacer=RecordingPacer(),
        sleep=lambda seconds: asyncio.sleep(0),
    )

    assert await http.get_json("https://api.lever.co/v0/postings/acme") == []
    assert deferred == [("api.lever.co", 2.0)]


@pytest.mark.parametrize("backend", ["memory", "redis"])
async def test_a_host_is_held_back_by_a_deferral_and_paced_at_its_configured_floor(backend):
    if backend == "memory":
        pacer = local_discovery_state(overrides={"slow.example": 0.08}).pacer
    else:
        broker = redis_broker()
        broker.ensure_up()
        pacer = redis_discovery_state(
            broker.client(), unique_prefix(), overrides={"slow.example": 0.08}
        ).pacer

    # A configured floor is slower than the caller's interval, and wins.
    started = time.monotonic()
    for _ in range(3):
        await pacer.acquire("slow.example", 0.01)
    assert time.monotonic() - started >= 2 * 0.08 - PACE_SLACK

    # A deferral holds the host back even though a token is due.
    await pacer.acquire("held.example", 0.01)
    await pacer.defer("held.example", 0.15)
    started = time.monotonic()
    await pacer.acquire("held.example", 0.01)
    assert time.monotonic() - started >= 0.15 - PACE_SLACK


async def test_the_in_process_bucket_spaces_requests_under_contention():
    pacer = LocalHostPacer()
    starts: list[float] = []

    async def request():
        await pacer.acquire("one.example", 0.02)
        starts.append(time.monotonic())

    await asyncio.gather(*(request() for _ in range(10)))
    ordered = sorted(starts)
    assert min(b - a for a, b in zip(ordered, ordered[1:], strict=False)) >= 0.02 - PACE_SLACK


# --- The gateway --------------------------------------------------------------------


async def test_crawl_board_refuses_a_board_named_under_another_provider():
    from personalos.bootstrap import build_tool_gateway
    from personalos.policy import IntentOrigin, ToolIntent

    reads: list[JobBoard] = []

    class Recording:
        async def list_board(self, board, *, queries=()):
            reads.append(board)
            return BoardListing(CrawlStatus.OK)

    gateway = build_tool_gateway(board_lister=Recording())

    def crawl(provider: str):
        return ToolIntent(
            server="job_providers",
            tool=CRAWL_BOARD_TOOL,
            arguments={"provider": provider, "board": _board().model_dump(mode="json")},
            origin=IntentOrigin.SYSTEM,
            mutating=False,
            requested_by="test",
        )

    assert not (await gateway.dispatch(crawl("lever"))).success
    assert (await gateway.dispatch(crawl("greenhouse"))).success
    assert [board.token for board in reads] == ["acme"]


# --- The store read -----------------------------------------------------------------


async def test_the_store_returns_recent_postings_that_fit_the_profile(factory):
    catalog = SqlPostingCatalog(factory)
    normalizer = DictPostingNormalizer()

    def posting(title: str, description: str, company: str):
        raw = fakes.raw_posting(id=company, title=title, description=description, company=company)
        return normalizer.normalize(raw)

    await catalog.observe(
        [posting("Senior Backend Engineer", "python and postgres", "Fresh")], seen_at=T0
    )
    await catalog.observe([posting("Florist", "arrange flowers", "Blooms")], seen_at=T0)
    await catalog.observe(
        [posting("Backend Engineer", "python", "Stale")], seen_at=T0 - timedelta(days=30)
    )
    store = SqlPostingStore(factory, window_days=14, clock=lambda: T0 + timedelta(hours=1))

    found = await store.recent(fakes.profile(), limit=10)

    assert [raw.payload["company"] for raw in found] == ["Fresh"]
    assert all(matches_profile(raw.payload, fakes.profile()) for raw in found)
    assert await store.recent(fakes.profile(), limit=0) == []


async def test_observing_a_posting_again_only_moves_last_seen_forward(factory):
    catalog = SqlPostingCatalog(factory)
    posting = DictPostingNormalizer().normalize(fakes.raw_posting())

    (first,) = await catalog.observe([posting], seen_at=T0)
    (again,) = await catalog.observe([posting], seen_at=T0 + timedelta(hours=6))
    (late,) = await catalog.observe([posting], seen_at=T0 + timedelta(hours=1))

    assert first.created and not again.created and not late.created
    assert first.job_posting_id == again.job_posting_id == late.job_posting_id
    session = factory()
    assert session.query(JobPostingModel).one().last_seen_at == T0 + timedelta(hours=6)
    session.close()


# --- A Job Search run reads the store -----------------------------------------------


def _store_backed_graph(factory, **overrides):
    provider = fakes.FakeProvider()
    ports = {
        "profile_store": fakes.FakeProfileStore(),
        "providers": [provider],
        "posting_source": SqlPostingStore(factory, clock=lambda: T0),
        "posting_catalog": SqlPostingCatalog(factory),
        "scorer": fakes.FakeScorer(),
        "evidence_checker": fakes.FakeEvidenceChecker(),
        "packet_builder": fakes.FakePacketBuilder(),
        "approval_gate": fakes.NoStandingApprovalGate(),
        "action_executor": fakes.FakeActionExecutor(),
        "application_store": fakes.FakeApplicationStore(),
        "event_emitter": fakes.FakeEventEmitter(),
    }
    ports.update(overrides)
    return JobSearchGraph(**ports).build(), ports


async def test_a_job_search_run_reads_the_store_and_calls_no_board(factory):
    stored = DictPostingNormalizer().normalize(
        RawPosting(provider="greenhouse", payload=fakes.raw_posting().payload)
    )
    await SqlPostingCatalog(factory).observe([stored], seen_at=T0)
    graph, ports = _store_backed_graph(factory)

    final = await graph.ainvoke(
        {"user_id": str(fakes.USER_ID), "prepare_application": False},
        config={"configurable": {"thread_id": "store-read"}},
    )

    assert ports["providers"][0].calls == []
    assert [raw["provider"] for raw in final["raw_postings"]] == ["greenhouse"]
    assert final["provider_failures"] == []
    assert len(final["shortlist"]) == 1
    # Read back, not discovered again: the same row, and no new one.
    assert [item["created"] for item in final["persisted_postings"]] == [False]
    assert count(factory, JobPostingModel) == 1


async def test_a_store_backed_run_reaches_an_action_only_through_the_approval_interrupt(factory):
    stored = DictPostingNormalizer().normalize(fakes.raw_posting())
    await SqlPostingCatalog(factory).observe([stored], seen_at=T0)
    graph, ports = _store_backed_graph(factory)

    final = await graph.ainvoke(
        {"user_id": str(fakes.USER_ID), "prepare_application": True},
        config={"configurable": {"thread_id": "store-approval"}},
    )

    assert "__interrupt__" in final
    assert [request["kind"] for request in final["approval_requests"]] == [
        ActionKind.SUBMIT_APPLICATION.value
    ]
    assert ports["action_executor"].executed == []


# --- Discovery never acts -------------------------------------------------------------


async def test_crawling_writes_postings_and_board_state_and_nothing_that_acts(factory):
    clock = Clock()
    add_boards(SqlJobBoardStore(factory, clock=clock), 6)
    worker = Worker(factory, local_discovery_state(), Boards(), clock)

    await worker.sweep.sweep()
    await worker.loop.run_until_idle()

    assert count(factory, JobPostingModel) == 12
    for model in (
        ApprovalModel,
        ApplicationModel,
        ToolExecutionModel,
        WorkflowModel,
    ):
        assert count(factory, model) == 0, model.__tablename__
    # The only events are the catalog's own news: one per posting discovered.
    session = factory()
    types = [event_type for (event_type,) in session.query(OutboxEventModel.type)]
    session.close()
    assert types == ["posting.discovered"] * 12


_DISCOVERY_MODULES = (
    "apps/worker/discovery.py",
    "apps/worker/discovery_state.py",
    "personalos/providers/crawl.py",
    "personalos/domain/discovery.py",
)
#: Names that would let discovery propose, approve or run an action, or start a run.
_ACTING_NAMES = {
    "ActionIntent",
    "ActionExecutor",
    "ActionKind",
    "ApprovalGate",
    "ApprovalDecision",
    "ApprovalQueue",
    "WorkflowCommandQueue",
    "interrupt",
    "build_worker_command_queue",
    "build_approval_queue",
}


@pytest.mark.parametrize("module", _DISCOVERY_MODULES)
def test_no_discovery_module_can_reach_an_action(module):
    root = Path(__file__).resolve().parents[2]
    tree = ast.parse((root / module).read_text())
    named = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    named |= {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            named |= {alias.name for alias in node.names}
    assert not named & _ACTING_NAMES, f"{module} names {sorted(named & _ACTING_NAMES)}"
