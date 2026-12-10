"""Discovery observability: the metrics, board health, and the views that show it.

The acceptance criteria of the discovery metrics issue, in process:

- A fixture crawl (real adapters over a mock transport, through the tool
  gateway, into a real catalog), a match stored, and one sample of the
  operational gauges give every Discovery dashboard panel a series to chart.
  `scripts/smoke_observability.py` checks the same panels in Grafana, on
  the compose stack, after its own fixture crawl.
- A board that fails every crawl for the configured window shows up in
  `personalos.discovery.boards.failing` (what DiscoveryBoardFailing fires
  on; `deploy/prometheus/tests/personalos.test.yml` fires and clears the
  rule itself), and one successful crawl takes it out again.
- Crawl lag grows while nothing crawls, and a board that suddenly lists
  nothing is flagged as emptied.
- The integrations and failures views list a degraded board with the
  `remove_or_revalidate` action, and re-validating or removing it works.

The redaction criterion (a seeded secret and posting text never reach a
label, log line or span) is in `tests/adversarial/test_telemetry_redaction.py`.
"""

import re
import sys
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from apps.api.main import create_app
from apps.api.routes.boards import get_board_health, get_job_board_registry
from apps.api.routes.failures import build_failure_services, get_failure_services
from apps.worker.discovery import FAILED, prime_discovery_metrics
from apps.worker.discovery_state import local_discovery_state
from personalos.domain.board_health import (
    REMOVE_OR_REVALIDATE,
    BoardHealthStatus,
    BoardProblem,
    assess_board,
    failing_for_seconds,
)
from personalos.domain.job_boards import BoardProbeResult, BoardProvider, CrawlStatus, JobBoard
from personalos.domain.job_search import Recommendation
from personalos.domain.operational_state import OperationalSnapshot
from personalos.executor.job_boards import JobBoardRegistry
from personalos.observability.metrics import CATALOG, Metric
from personalos.observability.metrics_setup import configure_metrics, reset_metrics
from personalos.observability.state_metrics import StateMetricsSampler
from personalos.persistence.job_boards import SqlJobBoardStore
from personalos.persistence.models import Base, JobBoardModel
from personalos.persistence.posting_matches import record_matches
from tests.fixtures.auth import bearer, install_test_auth
from tests.unit.test_discovery import (
    INTERVAL,
    SCHEDULE,
    T0,
    Boards,
    Clock,
    FailingFor,
    Worker,
    add_boards,
)

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))
import build_dashboards  # noqa: E402

DAY = 24 * 3600
_SERIES = re.compile(r"\bpersonalos_[a-z0-9_]+\b")


@pytest.fixture
def factory(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'discovery.db'}", connect_args={"timeout": 30})
    Base.metadata.create_all(engine)
    return sessionmaker(autocommit=False, autoflush=False, bind=engine)


@pytest.fixture
def reader():
    reader = InMemoryMetricReader()
    configure_metrics(reader=reader, install_global=False)
    try:
        yield reader
    finally:
        reset_metrics()


def points(reader: InMemoryMetricReader) -> dict[str, list[tuple[dict, float]]]:
    """Every exported data point, by Prometheus-style series name."""
    found: dict[str, list[tuple[dict, float]]] = {}
    data = reader.get_metrics_data()
    for resource in data.resource_metrics if data else ():
        for scope in resource.scope_metrics:
            for metric in scope.metrics:
                for point in metric.data.data_points:
                    value = getattr(point, "value", None)
                    if value is None:
                        value = getattr(point, "count", 0)
                    found.setdefault(metric.name, []).append((dict(point.attributes), value))
    return found


def gauge(reader: InMemoryMetricReader, spec, **labels) -> float | None:
    for attributes, value in points(reader).get(spec.name, ()):
        if all(attributes.get(k) == v for k, v in labels.items()):
            return value
    return None


def sampler_for(store: SqlJobBoardStore, clock: Clock, **health) -> StateMetricsSampler:
    """Publishes board health as the API's sampler does, from the store, at the clock's time."""
    return StateMetricsSampler(
        lambda: OperationalSnapshot(
            taken_at=clock(), discovery=store.health(now=clock(), schedule=SCHEDULE, **health)
        )
    ).install()


def _stored_match(recommendation: Recommendation) -> SimpleNamespace:
    """What `record_matches` reads of a stored `MatchOutcome`: its match's recommendation."""
    return SimpleNamespace(match=SimpleNamespace(recommendation=recommendation))


# --- Every Discovery panel has a series ----------------------------------------------


async def test_a_fixture_crawl_gives_every_discovery_panel_data(factory, reader):
    clock = Clock()
    boards = Boards(postings_per_board=3)
    added = add_boards(SqlJobBoardStore(factory, clock=clock), 4)
    failing = {added[0].id}
    worker = Worker(
        factory,
        local_discovery_state(),
        boards,
        clock,
        lister=lambda adapters: FailingFor(adapters, failing),
    )
    prime_discovery_metrics()

    await worker.sweep.sweep()
    outcomes = await worker.loop.run_until_idle()
    record_matches([_stored_match(Recommendation.APPLY), SimpleNamespace(match=None)])
    sampler = sampler_for(worker.store, clock)
    sampler.sample()
    try:
        exported = points(reader)
    finally:
        sampler.uninstall()

    assert sorted(o.outcome for o in outcomes).count(FAILED) == 1
    fetches = {(a["provider"], a["outcome"]): v for a, v in exported[Metric.DISCOVERY_FETCHES.name]}
    assert fetches[(added[0].provider.value, "failed")] == 1
    assert sum(v for (_, outcome), v in fetches.items() if outcome == "ok") == 3
    postings = {
        (a["provider"], a["change"]): v for a, v in exported[Metric.DISCOVERY_POSTINGS.name]
    }
    assert sum(v for (_, change), v in postings.items() if change == "new") == 9
    assert {a["recommendation"]: v for a, v in exported[Metric.DISCOVERY_MATCHES.name]}[
        "APPLY"
    ] == 1

    # Every series a Discovery panel queries was exported.
    by_series = {spec.prometheus_name: spec.name for spec in CATALOG}
    for uid, title, expr in build_dashboards.panel_queries():
        if uid != "personalos-discovery" or title in build_dashboards.ALERT_ONLY_PANELS:
            continue
        for series in _SERIES.findall(expr):
            name = by_series[series]
            assert exported.get(name), f"panel {title!r} has no data for {series}"


# --- A board failing for the window, and recovering ---------------------------------


async def test_a_board_failing_for_the_window_counts_as_failing_until_a_crawl_succeeds(
    factory, reader
):
    clock = Clock()
    added = add_boards(SqlJobBoardStore(factory, clock=clock), 3)
    bad = added[0]
    failing = {bad.id}
    worker = Worker(
        factory,
        local_discovery_state(),
        Boards(),
        clock,
        lister=lambda adapters: FailingFor(adapters, failing),
    )
    sampler = sampler_for(worker.store, clock, failing_after_seconds=DAY)
    provider = bad.provider.value

    async def crawl_at(when: datetime) -> None:
        clock.now = when
        await worker.sweep.sweep()
        await worker.loop.run_until_idle()

    def failing_now() -> float | None:
        sampler.sample()
        return gauge(reader, Metric.DISCOVERY_BOARDS_FAILING, provider=provider)

    try:
        await crawl_at(T0)  # the first failure
        assert failing_now() == 0
        # Backed off to two intervals (12h): the second failure.
        second = T0 + timedelta(seconds=2 * INTERVAL * 1.11)
        await crawl_at(second)
        assert worker.store.get(bad.id).consecutive_failures == 2
        assert failing_now() == 0  # failing ~13h: inside the window

        # Not crawled again until four intervals on; by then a day has passed
        # since the first failure.
        clock.now = second + timedelta(hours=12)
        board = worker.store.get(bad.id)
        assert failing_for_seconds(board, clock.now, SCHEDULE) >= DAY
        assert failing_now() == 1
        health = worker.store.health(now=clock.now, schedule=SCHEDULE)
        (flagged,) = health.unhealthy()
        assert (flagged.board_id, flagged.status, flagged.problem, flagged.action) == (
            bad.id,
            BoardHealthStatus.DOWN,
            BoardProblem.FAILING,
            REMOVE_OR_REVALIDATE,
        )

        # It answers again: the next crawl succeeds and it drops out.
        failing.clear()
        await crawl_at(second + timedelta(seconds=4 * INTERVAL * 1.11))
        assert worker.store.get(bad.id).last_status is CrawlStatus.OK
        assert failing_now() == 0
        assert worker.store.health(now=clock.now, schedule=SCHEDULE).unhealthy() == []
    finally:
        sampler.uninstall()


# --- Crawl lag -------------------------------------------------------------------------


async def test_crawl_lag_grows_while_nothing_crawls_and_drops_once_the_boards_are_read(
    factory, reader
):
    clock = Clock()
    add_boards(SqlJobBoardStore(factory, clock=clock), 3)
    worker = Worker(factory, local_discovery_state(), Boards(), clock)
    sampler = sampler_for(worker.store, clock)
    try:
        clock.now = T0 + timedelta(hours=2)  # due at T0, no worker crawling
        sampler.sample()
        assert gauge(reader, Metric.DISCOVERY_BOARD_LAG) == pytest.approx(2 * 3600)

        await worker.sweep.sweep()
        await worker.loop.run_until_idle()
        sampler.sample()
        assert gauge(reader, Metric.DISCOVERY_BOARD_LAG) == 0
    finally:
        sampler.uninstall()


# --- A board that suddenly lists nothing ---------------------------------------------


async def test_a_busy_board_that_suddenly_lists_nothing_is_flagged_as_emptied(factory, reader):
    clock = Clock()
    added = add_boards(SqlJobBoardStore(factory, clock=clock), 1)
    boards = Boards(postings_per_board=12)
    worker = Worker(factory, local_discovery_state(), boards, clock)
    sampler = sampler_for(worker.store, clock)
    try:
        await worker.sweep.sweep()
        await worker.loop.run_until_idle()
        sampler.sample()
        assert gauge(reader, Metric.DISCOVERY_BOARDS_EMPTIED, provider="greenhouse") == 0

        boards.postings_per_board = 0
        clock.now = T0 + timedelta(seconds=INTERVAL * 1.11)
        await worker.sweep.sweep()
        await worker.loop.run_until_idle()
        sampler.sample()
        assert gauge(reader, Metric.DISCOVERY_BOARDS_EMPTIED, provider="greenhouse") == 1
        (flagged,) = worker.store.health(now=clock.now, schedule=SCHEDULE).unhealthy()
        assert (flagged.board_id, flagged.problem, flagged.recent_postings) == (
            added[0].id,
            BoardProblem.EMPTIED,
            12,
        )
    finally:
        sampler.uninstall()


def test_a_board_that_was_always_empty_is_not_flagged():
    board = _board(last_status=CrawlStatus.OK, posting_count=0, last_crawled_at=T0)

    assert assess_board(board, T0, recent_postings=0).status is BoardHealthStatus.HEALTHY
    assert assess_board(board, T0, recent_postings=3).status is BoardHealthStatus.HEALTHY
    assert assess_board(board, T0, recent_postings=10).problem is BoardProblem.EMPTIED


def test_failing_time_is_the_backed_off_intervals_between_failures_plus_the_time_since():
    board = _board(last_status=CrawlStatus.FAILED, consecutive_failures=3, last_crawled_at=T0)

    # Failures 1 -> 2 were 12h apart, 2 -> 3 were 24h apart; and 1h since.
    assert failing_for_seconds(board, T0 + timedelta(hours=1), SCHEDULE) == (12 + 24 + 1) * 3600
    healthy = _board(last_status=CrawlStatus.OK, consecutive_failures=0, last_crawled_at=T0)
    assert failing_for_seconds(healthy, T0 + timedelta(days=9), SCHEDULE) == 0


def test_a_board_the_provider_no_longer_has_is_down_at_once():
    board = _board(last_status=CrawlStatus.NOT_FOUND, consecutive_failures=1, last_crawled_at=T0)

    health = assess_board(board, T0)

    assert (health.status, health.problem, health.action) == (
        BoardHealthStatus.DOWN,
        BoardProblem.NOT_FOUND,
        REMOVE_OR_REVALIDATE,
    )


def _board(**overrides) -> JobBoard:
    values = {
        "id": 7,
        "provider": BoardProvider.GREENHOUSE,
        "token": "acme",
        "company": "Acme",
        "enabled": True,
        "crawl_interval_seconds": INTERVAL,
        "added_by": "test",
        "created_at": T0 - timedelta(days=30),
        "updated_at": T0,
    }
    values.update(overrides)
    return JobBoard(**values)


# --- The integrations and failures views ---------------------------------------------


class _Probe:
    """Answers for the boards in `found`, and says the rest do not exist."""

    def __init__(self, found: set[str]):
        self.found = found

    async def probe(self, provider, token):
        return BoardProbeResult(posting_count=5) if token in self.found else None

    async def resolve(self, company):
        return []


def _degrade(factory, board_id: int) -> None:
    session = factory()
    try:
        row = session.get(JobBoardModel, board_id)
        row.last_status = CrawlStatus.FAILED.value
        row.consecutive_failures = 3
        row.last_crawled_at = datetime.utcnow() - timedelta(days=2)
        session.commit()
    finally:
        session.close()


def _api(factory, probe: _Probe) -> TestClient:
    store = SqlJobBoardStore(factory)
    app = create_app()
    app.dependency_overrides[get_failure_services] = lambda: build_failure_services(factory)
    app.dependency_overrides[get_job_board_registry] = lambda: JobBoardRegistry(store, probe)
    app.dependency_overrides[get_board_health] = lambda: lambda: store.health()
    return TestClient(install_test_auth(app), headers=bearer())


def test_a_degraded_board_is_listed_with_remove_or_revalidate_and_revalidating_clears_it(
    factory,
):
    store = SqlJobBoardStore(factory)
    healthy, broken = add_boards(store, 2)
    _degrade(factory, broken.id)
    client = _api(factory, _Probe(found={broken.token}))

    failures = client.get("/v1/failures/integrations")
    assert failures.status_code == 200, failures.text
    (listed,) = failures.json()["boards"]
    assert listed["board_id"] == broken.id
    assert listed["status"] == "down" and listed["action"] == REMOVE_OR_REVALIDATE
    assert "failed" in listed["reason"]

    health = client.get("/v1/boards/health").json()
    assert [b["board_id"] for b in health["boards"]] == [broken.id, healthy.id]

    validated = client.post(f"/v1/boards/{broken.id}/validate")
    assert validated.status_code == 200, validated.text
    assert validated.json()["consecutive_failures"] == 0
    assert client.get("/v1/failures/integrations").json()["boards"] == []


def test_revalidating_a_board_the_provider_no_longer_has_marks_it_not_found(factory):
    store = SqlJobBoardStore(factory)
    (board,) = add_boards(store, 1)
    client = _api(factory, _Probe(found=set()))

    validated = client.post(f"/v1/boards/{board.id}/validate")

    assert validated.status_code == 200, validated.text
    assert validated.json()["last_status"] == "not_found"
    (listed,) = client.get("/v1/failures/integrations").json()["boards"]
    assert (listed["problem"], listed["action"]) == ("not_found", REMOVE_OR_REVALIDATE)
    assert client.delete(f"/v1/boards/{board.id}").status_code == 200
    assert client.get("/v1/failures/integrations").json()["boards"] == []


def test_the_board_health_views_never_carry_a_token_field():
    from personalos.domain.board_health import BoardHealth

    assert not {"etag", "secret", "credential_ref"} & set(BoardHealth.model_fields)


# --- The quick start's fixture crawl (what the compose smoke test runs) -------------


async def test_the_quick_start_worker_crawls_fixture_boards_through_the_gateway(factory, reader):
    from apps.worker.discovery import CrawlLoop, DiscoverySweep
    from apps.worker.fake_providers import SAMPLE_POSTINGS
    from personalos.bootstrap import build_board_lister
    from personalos.graphs.job_search import DictPostingNormalizer
    from personalos.persistence.job_postings import SqlPostingCatalog
    from personalos.providers.fake import FixtureBoardLister

    clock = Clock()
    store = SqlJobBoardStore(factory, clock=clock)
    for token in ("fixture-robotics", "broken-fixture", "gone-fixture"):
        store.create(
            provider=BoardProvider.GREENHOUSE,
            token=token,
            company="Example Robotics",
            added_by="test",
            crawl_interval_seconds=INTERVAL,
        )
    state = local_discovery_state()
    fixture = FixtureBoardLister(SAMPLE_POSTINGS)
    loop = CrawlLoop(
        store=store,
        queue=state.queue,
        lock=state.lock,
        lister=build_board_lister(lister=fixture),
        catalog=SqlPostingCatalog(factory, clock=clock),
        normalizer=DictPostingNormalizer(),
        schedule=SCHEDULE,
        clock=clock,
    )
    await DiscoverySweep(store, state.queue, schedule=SCHEDULE, clock=clock).sweep()
    await loop.run_until_idle()

    assert sorted(fixture.calls) == ["broken-fixture", "fixture-robotics", "gone-fixture"]
    fetches = {a["outcome"]: v for a, v in points(reader)[Metric.DISCOVERY_FETCHES.name]}
    assert fetches == {"ok": 1, "failed": 1, "not_found": 1}
    statuses = {b.token: b.last_status for b in store.boards()}
    assert statuses == {
        "fixture-robotics": CrawlStatus.OK,
        "broken-fixture": CrawlStatus.FAILED,
        "gone-fixture": CrawlStatus.NOT_FOUND,
    }
