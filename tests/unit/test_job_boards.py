"""The job board registry: seeding, validation on add, Workday's acknowledgement, resolution.

Every provider read is served from `tests/fixtures/board_registry.json`
through an `httpx.MockTransport`; nothing here reaches the network (and
`tests/conftest.py` would fail a test that tried).
"""

import json
from pathlib import Path

import httpx
import pytest
from click.testing import CliRunner
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker

from apps.api.main import create_app
from apps.api.routes.boards import get_job_board_registry
from personalos import bootstrap
from personalos.domain.errors import Conflict, NotFound, ValidationFailed
from personalos.domain.job_boards import (
    SEED_ACTOR,
    BoardProvider,
    BoardUnreachable,
    CrawlStatus,
    JobBoardInput,
    candidate_slugs,
    env_board_seeds,
    normalize_token,
)
from personalos.domain.ownership import SYSTEM_ACCESS, ActorScope
from personalos.executor.job_boards import JobBoardRegistry
from personalos.persistence.job_boards import SqlJobBoardStore
from personalos.persistence.models import Base, JobBoardModel
from personalos.providers.board_probe import PublicBoardProbe
from personalos.providers.greenhouse import GreenhouseProvider
from personalos.providers.http import ProviderHttp
from tests.fixtures import job_search_fakes as fakes
from tests.fixtures.auth import bearer, install_test_auth

FIXTURE = json.loads(
    (Path(__file__).resolve().parents[1] / "fixtures" / "board_registry.json").read_text()
)
ALICE = ActorScope.of("alice")
BOB = ActorScope.of("bob")


# --- Wiring ----------------------------------------------------------------------


class RecordedBoards:
    """Answers provider requests from the recorded fixture; counts what was asked."""

    def __init__(self, routes=None, *, fail_with: Exception | None = None, status: int = 0):
        self.routes = FIXTURE["routes"] if routes is None else routes
        self.fail_with = fail_with
        self.status = status
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.fail_with is not None:
            raise self.fail_with
        if self.status:
            return httpx.Response(self.status, json={"error": "upstream trouble"})
        key = f"{request.method} {request.url.copy_with(query=None)}"
        if key in self.routes:
            return httpx.Response(200, json=self.routes[key])
        host = request.url.host
        body = next(
            (body for suffix, body in FIXTURE["not_found"].items() if host.endswith(suffix)),
            {"error": "not found"},
        )
        return httpx.Response(404, json=body)


def probe_over(transport: RecordedBoards) -> PublicBoardProbe:
    client = httpx.AsyncClient(transport=httpx.MockTransport(transport))
    return PublicBoardProbe(client=client, min_interval=0)


@pytest.fixture
def factory(tmp_path: Path) -> sessionmaker:
    engine = create_engine(f"sqlite:///{tmp_path / 'boards.db'}", connect_args={"timeout": 30})
    Base.metadata.create_all(engine)
    return sessionmaker(autocommit=False, autoflush=False, bind=engine)


@pytest.fixture
def store(factory) -> SqlJobBoardStore:
    return SqlJobBoardStore(factory)


@pytest.fixture
def boards() -> RecordedBoards:
    return RecordedBoards()


@pytest.fixture
def registry(store, boards) -> JobBoardRegistry:
    return JobBoardRegistry(store, probe_over(boards))


def _rows(factory) -> list[JobBoardModel]:
    session = factory()
    try:
        return session.query(JobBoardModel).order_by(JobBoardModel.id).all()
    finally:
        session.close()


def _env(monkeypatch, *, greenhouse=None, lever=None, ashby=None, workday=None):
    monkeypatch.setattr(bootstrap.settings, "greenhouse_boards", greenhouse or {})
    monkeypatch.setattr(bootstrap.settings, "lever_sites", lever or {})
    monkeypatch.setattr(bootstrap.settings, "ashby_boards", ashby or {})
    monkeypatch.setattr(bootstrap.settings, "workday_sites", workday or {})


# --- Seeding from the environment -------------------------------------------------


def test_seeding_from_the_environment_is_idempotent_and_creates_one_row_per_board(
    monkeypatch, factory
):
    _env(
        monkeypatch,
        greenhouse={"acme": "Acme", "globex": "Globex"},
        lever={"eu/initech": "Initech"},
        ashby={"hooli": "Hooli"},
        workday={"Umbrella.WD5.myworkdayjobs.com/External": "Umbrella"},
    )

    first = bootstrap.seed_job_boards(factory)
    second = bootstrap.seed_job_boards(factory)
    third = bootstrap.seed_job_boards(factory)

    rows = _rows(factory)
    assert sorted((row.provider, row.token) for row in rows) == [
        ("ashby", "hooli"),
        ("greenhouse", "acme"),
        ("greenhouse", "globex"),
        ("lever", "eu/initech"),
        # The host is stored lower-cased, the site as written.
        ("workday", "umbrella.wd5.myworkdayjobs.com/External"),
    ]
    assert len(first.created) == 5 and not first.existing
    assert not second.created and len(second.existing) == 5
    assert not third.created
    assert {row.added_by for row in rows} == {SEED_ACTOR}


def test_a_seeded_workday_site_waits_disabled_for_an_acknowledgement(monkeypatch, factory):
    _env(
        monkeypatch,
        greenhouse={"acme": "Acme"},
        workday={"umbrella.wd5.myworkdayjobs.com/Ext": "U"},
    )

    bootstrap.seed_job_boards(factory)

    enabled = {row.provider: bool(row.enabled) for row in _rows(factory)}
    assert enabled == {"greenhouse": True, "workday": False}


def test_reseeding_leaves_a_change_made_through_the_registry_alone(monkeypatch, factory, store):
    _env(monkeypatch, greenhouse={"acme": "Acme"})
    bootstrap.seed_job_boards(factory)
    (board,) = store.boards()
    store.set_enabled(board.id, False, access=SYSTEM_ACCESS)

    bootstrap.seed_job_boards(factory)

    (again,) = store.boards()
    assert again.id == board.id and again.enabled is False


def test_a_malformed_seed_is_skipped_without_stopping_the_rest(monkeypatch, factory):
    _env(monkeypatch, greenhouse={"acme": "Acme", "not a token!": "Bad"}, workday={"nope": "X"})

    report = bootstrap.seed_job_boards(factory)

    assert [(row.provider, row.token) for row in _rows(factory)] == [("greenhouse", "acme")]
    assert [entry for entry, _ in report.skipped] == [
        "GREENHOUSE_BOARDS['not a token!']",
        "WORKDAY_SITES['nope']",
    ]


def test_the_worker_builds_its_providers_from_the_enabled_rows(monkeypatch, factory, store):
    _env(
        monkeypatch,
        greenhouse={"acme": "Acme"},
        lever={"acme": "Acme"},
        workday={"acme.wd5.myworkdayjobs.com/AcmeCareers": "Acme"},
    )

    providers = bootstrap.configured_job_providers(factory)
    # Workday is seeded but off until someone acknowledges its terms.
    assert [p.name for p in providers] == ["greenhouse", "lever"]

    workday = store.find(BoardProvider.WORKDAY, "acme.wd5.myworkdayjobs.com/AcmeCareers")
    store.set_enabled(workday.id, True, access=SYSTEM_ACCESS, acknowledge_terms=True)
    lever = store.find(BoardProvider.LEVER, "acme")
    store.set_enabled(lever.id, False, access=SYSTEM_ACCESS)

    assert [p.name for p in bootstrap.configured_job_providers(factory)] == [
        "greenhouse",
        "workday",
    ]


# --- Adding a board ---------------------------------------------------------------


async def test_adding_a_board_with_a_valid_token_stores_it(registry, factory, boards):
    added = await registry.add(JobBoardInput(provider="greenhouse", token="acme"), access=ALICE)

    assert (added.provider, added.token, added.enabled) == (BoardProvider.GREENHOUSE, "acme", True)
    # Greenhouse reports the employer's name; it is used when none is given.
    assert added.company == "Acme Robotics"
    assert added.added_by == "alice"
    assert len(_rows(factory)) == 1
    # Exactly one read of the provider's public API.
    assert [str(r.url) for r in boards.requests] == [
        "https://boards-api.greenhouse.io/v1/boards/acme"
    ]


async def test_an_ashby_board_records_its_listed_posting_count(registry):
    added = await registry.add(
        JobBoardInput(provider="ashby", token="acmerobotics", company="Acme"), access=ALICE
    )

    assert added.company == "Acme"
    assert added.posting_count == 1  # the unlisted posting does not count


async def test_an_invalid_token_is_rejected_and_nothing_is_stored(registry, factory):
    with pytest.raises(ValidationFailed, match="greenhouse has no board 'nosuchco'"):
        await registry.add(JobBoardInput(provider="greenhouse", token="nosuchco"), access=ALICE)

    assert _rows(factory) == []


async def test_a_malformed_token_is_rejected_without_asking_the_provider(registry, factory, boards):
    with pytest.raises(ValidationFailed, match="invalid lever board"):
        await registry.add(JobBoardInput(provider="lever", token="../../etc"), access=ALICE)

    assert boards.requests == [] and _rows(factory) == []


@pytest.mark.parametrize(
    "transport",
    [
        RecordedBoards(fail_with=httpx.ConnectError("Name or service not known")),
        RecordedBoards(fail_with=httpx.ReadTimeout("timed out")),
        RecordedBoards(status=503),
    ],
    ids=["unreachable-host", "timeout", "server-error"],
)
async def test_an_unreachable_provider_is_rejected_and_nothing_is_stored(store, factory, transport):
    registry = JobBoardRegistry(store, probe_over(transport))

    with pytest.raises(BoardUnreachable, match="could not ask greenhouse about board 'acme'"):
        await registry.add(JobBoardInput(provider="greenhouse", token="acme"), access=ALICE)

    assert _rows(factory) == []
    # One attempt: a probe does not retry.
    assert len(transport.requests) == 1


async def test_a_board_already_registered_is_a_conflict_without_a_network_read(registry, boards):
    await registry.add(JobBoardInput(provider="greenhouse", token="acme"), access=ALICE)
    asked = len(boards.requests)

    with pytest.raises(Conflict, match="already registered"):
        await registry.add(JobBoardInput(provider="greenhouse", token="acme"), access=BOB)
    assert len(boards.requests) == asked


# --- Workday's acknowledgement ----------------------------------------------------

WORKDAY_SITE = "acmerobotics.wd5.myworkdayjobs.com/External"


async def test_a_workday_site_cannot_be_added_without_the_acknowledgement(
    registry, factory, boards
):
    with pytest.raises(ValidationFailed, match="robots.txt"):
        await registry.add(JobBoardInput(provider="workday", token=WORKDAY_SITE), access=ALICE)

    assert _rows(factory) == [] and boards.requests == []


async def test_a_workday_site_added_with_the_acknowledgement_records_who_and_when(registry):
    added = await registry.add(
        JobBoardInput(provider="workday", token=WORKDAY_SITE, acknowledge_terms=True),
        access=ALICE,
    )

    assert added.enabled is True
    assert added.terms_acknowledged_by == "alice"
    assert added.terms_acknowledged_at is not None
    assert added.posting_count == 42


async def test_a_workday_board_cannot_be_enabled_without_the_acknowledgement(registry, store):
    added = await registry.add(
        JobBoardInput(provider="workday", token=WORKDAY_SITE, enabled=False), access=ALICE
    )
    assert added.enabled is False and added.terms_acknowledged_at is None

    with pytest.raises(ValidationFailed, match="opt-in per employer"):
        registry.enable(added.id, access=ALICE)
    assert store.get(added.id).enabled is False

    enabled = registry.enable(added.id, access=ALICE, acknowledge_terms=True)
    assert enabled.enabled is True and enabled.terms_acknowledged_by == "alice"

    # Once acknowledged, turning it off and on again needs no second one.
    registry.disable(added.id, access=ALICE)
    assert registry.enable(added.id, access=ALICE).enabled is True


def test_the_table_itself_refuses_an_enabled_workday_row_without_an_acknowledgement(factory):
    session = factory()
    try:
        session.add(
            JobBoardModel(
                provider="workday",
                token=WORKDAY_SITE,
                company="Acme",
                enabled=True,
                crawl_interval_seconds=3600,
                consecutive_failures=0,
                added_by="sneaky",
            )
        )
        with pytest.raises(IntegrityError):
            session.commit()
    finally:
        session.rollback()
        session.close()


# --- Ownership --------------------------------------------------------------------


async def test_an_actor_changes_only_the_boards_it_added(registry):
    added = await registry.add(JobBoardInput(provider="greenhouse", token="acme"), access=ALICE)

    with pytest.raises(NotFound):
        registry.disable(added.id, access=BOB)
    with pytest.raises(NotFound):
        registry.remove(added.id, access=BOB)

    assert registry.disable(added.id, access=BOB, include_unowned=True).enabled is False
    assert registry.remove(added.id, access=ALICE).id == added.id
    assert registry.boards() == []


# --- Company to board resolution --------------------------------------------------


def test_candidate_slugs_are_few_and_most_likely_first():
    assert candidate_slugs("Stripe, Inc.") == ["stripe", "stripe-inc", "stripeinc"]
    assert candidate_slugs("Acme Robotics") == [
        "acmerobotics",
        "acme-robotics",
        "acme",
        "acme-robotics-inc",
    ]
    assert candidate_slugs("Zürich Böse & Co") == [
        "zurichboseand",
        "zurich-bose-and",
        "zurich",
        "zurich-bose-and-inc",
    ]
    with pytest.raises(ValidationFailed):
        candidate_slugs("!!!")


async def test_resolution_finds_candidates_on_all_four_apis_from_recorded_responses(
    registry, boards
):
    candidates = await registry.resolve(FIXTURE["company"])

    found = {(c.provider.value, c.token): c for c in candidates}
    assert set(found) == {
        ("greenhouse", "acme"),
        ("lever", "acme-robotics"),
        ("ashby", "acmerobotics"),
        ("workday", WORKDAY_SITE),
    }
    assert found[("greenhouse", "acme")].company_name == "Acme Robotics"
    assert found[("ashby", "acmerobotics")].posting_count == 1
    assert found[("workday", WORKDAY_SITE)].posting_count == 42
    assert found[("workday", WORKDAY_SITE)].requires_terms_acknowledgement is True
    assert not any(c.registered for c in candidates)

    # A handful of reads, only against the documented read endpoints.
    hosts = {r.url.host for r in boards.requests}
    assert len(boards.requests) <= 4 * 3 + 6
    assert all(
        host in {"boards-api.greenhouse.io", "api.lever.co", "api.ashbyhq.com"}
        or host.endswith(".myworkdayjobs.com")
        for host in hosts
    )
    assert all(
        "/wday/cxs/" in r.url.path
        for r in boards.requests
        if r.url.host.endswith("workdayjobs.com")
    )


async def test_resolution_marks_a_board_that_is_already_registered(registry):
    await registry.add(JobBoardInput(provider="greenhouse", token="acme"), access=ALICE)

    candidates = await registry.resolve(FIXTURE["company"])

    registered = {(c.provider.value, c.token) for c in candidates if c.registered}
    assert registered == {("greenhouse", "acme")}


async def test_resolution_adds_nothing(registry, factory):
    await registry.resolve(FIXTURE["company"])
    assert _rows(factory) == []


async def test_resolution_with_no_provider_reachable_says_so(store):
    transport = RecordedBoards(fail_with=httpx.ConnectError("network is down"))
    registry = JobBoardRegistry(store, probe_over(transport))

    with pytest.raises(BoardUnreachable, match="no job board provider could be reached"):
        await registry.resolve(FIXTURE["company"])


async def test_resolution_finding_nothing_is_an_empty_answer(registry):
    assert await registry.resolve("Totally Unknown Company") == []


# --- Crawl bookkeeping ------------------------------------------------------------


async def test_an_adapter_records_how_each_board_answered(store):
    store.create(provider="greenhouse", token="acme", company="Acme", added_by="alice")
    store.create(provider="greenhouse", token="gone", company="Gone", added_by="alice")

    def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/acme/jobs"):
            return httpx.Response(200, json={"jobs": [{"id": 1, "title": "A"}, {"id": 2}]})
        return httpx.Response(404, json={"error": "not found"})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
    provider = GreenhouseProvider(
        {"acme": "Acme", "gone": "Gone"},
        http=ProviderHttp("greenhouse", client=client, min_interval=0),
        recorder=store,
    )

    await provider.search(fakes.profile())
    await provider.search(fakes.profile())

    acme = store.find(BoardProvider.GREENHOUSE, "acme")
    gone = store.find(BoardProvider.GREENHOUSE, "gone")
    assert (acme.last_status, acme.posting_count, acme.consecutive_failures) == (
        CrawlStatus.OK,
        2,
        0,
    )
    assert acme.last_crawled_at is not None
    assert (gone.last_status, gone.consecutive_failures) == (CrawlStatus.NOT_FOUND, 2)


# --- Shapes -----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("provider", "token", "stored"),
    [
        ("greenhouse", " acme ", "acme"),
        ("lever", "eu/globex", "eu/globex"),
        ("ashby", "acme.robotics", "acme.robotics"),
        (
            "workday",
            "ACME.WD5.myworkdayjobs.com/AcmeCareers",
            "acme.wd5.myworkdayjobs.com/AcmeCareers",
        ),
    ],
)
def test_tokens_are_stored_in_one_form(provider, token, stored):
    assert normalize_token(provider, token) == stored


@pytest.mark.parametrize(
    ("provider", "token"),
    [
        ("greenhouse", "acme/jobs"),
        ("lever", "us/acme"),
        ("workday", "acme.example.com/Careers"),
        ("workday", "acme.wd5.myworkdayjobs.com"),
    ],
)
def test_misshapen_tokens_are_refused(provider, token):
    with pytest.raises(ValidationFailed):
        normalize_token(provider, token)


def test_env_seeds_name_the_setting_a_bad_entry_came_from():
    seeds, skipped = env_board_seeds({"ok": "Ok"}, {"bad site": "X"}, {}, {})
    assert [(s.provider, s.token) for s in seeds] == [(BoardProvider.GREENHOUSE, "ok")]
    assert skipped[0][0] == "LEVER_SITES['bad site']"


# --- API --------------------------------------------------------------------------


@pytest.fixture
def api(registry) -> TestClient:
    app = create_app()
    app.dependency_overrides[get_job_board_registry] = lambda: registry
    return TestClient(install_test_auth(app), headers=bearer("alice"))


def test_api_adds_lists_disables_and_removes_a_board(api):
    created = api.post("/v1/boards", json={"provider": "greenhouse", "token": "acme"})
    assert created.status_code == 201, created.text
    board = created.json()
    assert created.headers["Location"] == f"/v1/boards/{board['id']}"
    assert board["url"] == "https://boards.greenhouse.io/acme"
    assert board["added_by"] == "alice"

    listed = api.get("/v1/boards").json()["boards"]
    assert [b["token"] for b in listed] == ["acme"]

    disabled = api.post(f"/v1/boards/{board['id']}/disable")
    assert disabled.status_code == 200 and disabled.json()["enabled"] is False
    assert api.get("/v1/boards", params={"enabled": "true"}).json()["boards"] == []

    assert api.delete(f"/v1/boards/{board['id']}").status_code == 200
    assert api.get("/v1/boards").json()["boards"] == []


def test_api_rejects_an_invalid_token_and_an_unacknowledged_workday_site(api):
    invalid = api.post("/v1/boards", json={"provider": "greenhouse", "token": "nosuchco"})
    assert invalid.status_code == 422
    assert "has no board 'nosuchco'" in invalid.json()["message"]

    workday = api.post("/v1/boards", json={"provider": "workday", "token": WORKDAY_SITE})
    assert workday.status_code == 422
    assert "robots.txt" in workday.json()["message"]

    assert api.get("/v1/boards").json()["boards"] == []


def test_api_scopes_changes_to_the_actor_that_added_the_board(api):
    board = api.post("/v1/boards", json={"provider": "greenhouse", "token": "acme"}).json()
    bob = bearer("bob", scopes="read,write")

    assert api.post(f"/v1/boards/{board['id']}/disable", headers=bob).status_code == 404
    assert api.delete(f"/v1/boards/{board['id']}", headers=bob).status_code == 404
    # Everyone may see the registry.
    assert len(api.get("/v1/boards", headers=bob).json()["boards"]) == 1
    # An admin token manages every board.
    admin = bearer("carol", scopes="read,write,admin")
    assert api.post(f"/v1/boards/{board['id']}/disable", headers=admin).status_code == 200


def test_api_enables_a_workday_site_only_with_the_acknowledgement(api):
    board = api.post(
        "/v1/boards", json={"provider": "workday", "token": WORKDAY_SITE, "enabled": False}
    ).json()

    refused = api.post(f"/v1/boards/{board['id']}/enable")
    assert refused.status_code == 422
    enabled = api.post(f"/v1/boards/{board['id']}/enable", json={"acknowledge_terms": True})
    assert enabled.status_code == 200 and enabled.json()["terms_acknowledged_by"] == "alice"


def test_api_resolves_a_company_without_adding_anything(api):
    response = api.get("/v1/boards/resolve", params={"company": FIXTURE["company"]})

    assert response.status_code == 200
    assert len(response.json()["candidates"]) == 4
    assert api.get("/v1/boards").json()["boards"] == []


def test_api_reports_an_unreachable_provider_as_a_bad_gateway(store):
    registry = JobBoardRegistry(
        store, probe_over(RecordedBoards(fail_with=httpx.ConnectError("down")))
    )
    app = create_app()
    app.dependency_overrides[get_job_board_registry] = lambda: registry
    api = TestClient(install_test_auth(app), headers=bearer("alice"))

    response = api.post("/v1/boards", json={"provider": "lever", "token": "acme"})

    assert response.status_code == 502
    assert response.json()["error_code"] == "retryable"
    assert api.get("/v1/boards").json()["boards"] == []


def test_api_needs_a_token(registry):
    app = create_app()
    app.dependency_overrides[get_job_board_registry] = lambda: registry
    assert TestClient(install_test_auth(app)).get("/v1/boards").status_code == 401


# --- CLI --------------------------------------------------------------------------


@pytest.fixture
def cli_registry(monkeypatch, registry):
    monkeypatch.setattr(bootstrap, "build_job_board_registry", lambda *a, **k: registry)
    return registry


def test_cli_adds_lists_disables_and_removes_a_board(cli_registry, monkeypatch):
    from personalos.cli import cli

    _env(monkeypatch)
    runner = CliRunner()

    added = runner.invoke(cli, ["boards", "add", "greenhouse", "acme", "--actor", "alice"])
    assert added.exit_code == 0, added.output
    assert "added board 1: greenhouse acme (Acme Robotics)" in added.output

    listed = runner.invoke(cli, ["boards", "list"])
    assert listed.exit_code == 0 and "acme" in listed.output and "never" in listed.output

    disabled = runner.invoke(cli, ["boards", "disable", "1"])
    assert disabled.exit_code == 0 and cli_registry.boards()[0].enabled is False

    removed = runner.invoke(cli, ["boards", "remove", "1", "--yes"])
    assert removed.exit_code == 0 and cli_registry.boards() == []


def test_cli_refuses_an_invalid_token_and_an_unacknowledged_workday_site(cli_registry):
    from personalos.cli import cli

    runner = CliRunner()
    invalid = runner.invoke(cli, ["boards", "add", "greenhouse", "nosuchco"])
    assert invalid.exit_code != 0 and "has no board 'nosuchco'" in invalid.output

    workday = runner.invoke(cli, ["boards", "add", "workday", WORKDAY_SITE])
    assert workday.exit_code != 0 and "--acknowledge-terms" in workday.output
    acknowledged = runner.invoke(
        cli, ["boards", "add", "workday", WORKDAY_SITE, "--acknowledge-terms"]
    )
    assert acknowledged.exit_code == 0, acknowledged.output
    assert [b.provider for b in cli_registry.boards()] == [BoardProvider.WORKDAY]


def test_cli_resolves_and_adds_only_what_is_confirmed(cli_registry):
    from personalos.cli import cli

    # Confirm the first candidate offered, decline the rest.
    result = CliRunner().invoke(
        cli, ["boards", "resolve", FIXTURE["company"], "--add"], input="y\nn\nn\n"
    )

    assert result.exit_code == 0, result.output
    assert "needs --acknowledge-terms" in result.output
    assert [(b.provider.value, b.token) for b in cli_registry.boards()] == [("greenhouse", "acme")]


def test_cli_warns_that_a_removed_seeded_board_comes_back(cli_registry, monkeypatch, factory):
    from personalos.cli import cli

    _env(monkeypatch, greenhouse={"acme": "Acme"})
    bootstrap.seed_job_boards(factory)
    (board,) = cli_registry.boards()

    result = CliRunner().invoke(cli, ["boards", "remove", str(board.id), "--yes"])

    assert result.exit_code == 0
    assert "still named in GREENHOUSE_BOARDS" in result.output
