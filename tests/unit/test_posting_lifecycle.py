"""Incremental fetch and the posting lifecycle.

The acceptance criteria of the incremental-fetch issue:

- A second crawl of an unchanged board makes one list request and no detail
  request (on Redis's seen-set and on its Postgres mirror).
- An edited description updates the existing row and bumps its content
  version instead of creating a row.
- A posting missing from two consecutive successful crawls is closed; missing
  from one, or missing during a failed crawl, it stays open.
- A closed posting that reappears is reopened.
- Retention removes old closed postings no application references and keeps
  the referenced ones.
- The migration preserves every `applications.job_posting_id`.

The board answers from an `httpx.MockTransport` speaking Greenhouse's Job
Board API, through the real adapter, `ProviderHttp`, the tool gateway's
`job_providers.crawl_board`, and the worker's `CrawlLoop`.
"""

import importlib.util
from datetime import datetime, timedelta
from pathlib import Path
from uuid import uuid4

import httpx
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from apps.worker.discovery import CRAWLED, FAILED, CrawlLoop
from apps.worker.discovery_state import local_discovery_state, redis_discovery_state
from personalos.bootstrap import build_board_lister
from personalos.domain.discovery import (
    BoardListing,
    CrawlSchedule,
    KnownPostings,
    PostingEventType,
    SeenPosting,
)
from personalos.domain.job_boards import BoardProvider, CrawlStatus, JobBoard
from personalos.domain.job_search import RawPosting, posting_identity_key
from personalos.domain.retention import RetentionClass, RetentionPolicy
from personalos.graphs.job_search import DictPostingNormalizer
from personalos.persistence.job_boards import SqlJobBoardStore
from personalos.persistence.job_postings import SqlPostingCatalog, SqlPostingStore
from personalos.persistence.models import (
    ApplicationModel,
    Base,
    JobBoardModel,
    JobPostingEmbeddingModel,
    JobPostingModel,
    OutboxEventModel,
    UserModel,
)
from personalos.persistence.retention import RetentionSweeper
from personalos.providers import workday
from personalos.providers.base import ProviderUnavailable
from personalos.providers.crawl import ProviderBoardLister
from personalos.providers.http import ProviderHttp
from tests.fixtures import job_search_fakes as fakes
from tests.support.redis_broker import drop_prefix, redis_broker, unique_prefix

T0 = datetime(2026, 12, 7, 9, 0)
INTERVAL = 6 * 3600
SCHEDULE = CrawlSchedule(jitter_fraction=0.1, initial_spread_seconds=0)
#: Far enough on that the board is due again even after two failures' backoff.
STEP = timedelta(seconds=10 * INTERVAL)
ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def factory(tmp_path: Path) -> sessionmaker:
    engine = create_engine(f"sqlite:///{tmp_path / 'lifecycle.db'}", connect_args={"timeout": 30})
    Base.metadata.create_all(engine)
    return sessionmaker(autocommit=False, autoflush=False, bind=engine)


@pytest.fixture(params=["postgres-mirror", "redis"])
def state(request):
    """The worker's discovery state: in-process (seen-set read from Postgres) or Redis."""
    if request.param == "postgres-mirror":
        yield local_discovery_state()
        return
    broker = redis_broker()
    broker.ensure_up()
    prefix = unique_prefix()
    client = broker.client()
    yield redis_discovery_state(client, prefix)
    drop_prefix(client, prefix)


# --- A Greenhouse board ------------------------------------------------------------


class GreenhouseBoard:
    """Greenhouse's Job Board API for one board, counting how it is asked.

    `GET /v1/boards/<token>/jobs` lists (with each job's `content` when
    `content=true`); `GET /v1/boards/<token>/jobs/<id>` is one job with its
    content. With `etags`, the list carries an `ETag` and answers a matching
    `If-None-Match` with `304`.
    """

    def __init__(self, token: str = "acme", *, jobs: int = 3, etags: bool = False):
        self.token = token
        self.etags = etags
        self.generation = 0
        self.jobs: dict[int, dict] = {}
        for k in range(jobs):
            self.add(1001 + k, f"Backend Engineer {k}", f"Python and Postgres, team {k}.")
        self.reset()

    def reset(self) -> None:
        self.lists = 0
        self.content_lists = 0
        self.details = 0
        self.not_modified = 0

    def add(self, job_id: int, title: str, description: str) -> None:
        self.generation += 1
        self.jobs[job_id] = {
            "id": job_id,
            "title": title,
            "description": description,
            "updated_at": f"2026-12-0{1 + self.generation % 9}T00:00:{self.generation:02d}Z",
        }

    def edit(self, job_id: int, description: str) -> None:
        job = self.jobs[job_id]
        self.add(job_id, job["title"], description)

    def remove(self, job_id: int) -> None:
        self.generation += 1
        self.jobs.pop(job_id)

    def _job(self, job: dict, *, content: bool) -> dict:
        body = {
            "id": job["id"],
            "title": job["title"],
            "updated_at": job["updated_at"],
            "absolute_url": f"https://boards.greenhouse.io/{self.token}/jobs/{job['id']}",
            "location": {"name": "Remote"},
        }
        if content:
            body["content"] = f"<p>{job['description']}</p>"
        return body

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        prefix = f"/v1/boards/{self.token}/jobs"
        path = request.url.path
        if path == prefix:
            self.lists += 1
            etag = f'"g{self.generation}"'
            if self.etags and request.headers.get("If-None-Match") == etag:
                self.not_modified += 1
                return httpx.Response(304, headers={"ETag": etag})
            content = request.url.params.get("content") == "true"
            self.content_lists += content
            headers = {"ETag": etag} if self.etags else {}
            jobs = [self._job(job, content=content) for job in self.jobs.values()]
            return httpx.Response(
                200, json={"jobs": jobs, "meta": {"total": len(jobs)}}, headers=headers
            )
        if path.startswith(f"{prefix}/"):
            self.details += 1
            job = self.jobs.get(int(path.rsplit("/", 1)[1]))
            if job is None:
                return httpx.Response(404)
            return httpx.Response(200, json=self._job(job, content=True))
        return httpx.Response(404)


class Flaky:
    """A lister that fails while `down` is set."""

    def __init__(self, inner):
        self.inner = inner
        self.down = False

    async def list_board(self, board: JobBoard, *, queries=(), known=None) -> BoardListing:
        if self.down:
            raise ProviderUnavailable(f"{board.token} answered HTTP 503")
        return await self.inner.list_board(board, queries=queries, known=known)


class Rig:
    """One board, crawled through the gateway by the worker's crawl loop."""

    def __init__(self, factory, state, board: GreenhouseBoard):
        self.factory = factory
        self.board = board
        self.now = T0
        self.store = SqlJobBoardStore(factory, clock=lambda: self.now)
        self.registered = self.store.create(
            provider=BoardProvider.GREENHOUSE,
            token=board.token,
            company="Acme",
            added_by="test",
            crawl_interval_seconds=INTERVAL,
        )
        adapters = ProviderBoardLister(
            state.pacer,
            client=httpx.AsyncClient(transport=httpx.MockTransport(board)),
            intervals=dict.fromkeys(BoardProvider, 0.0),
        )
        self.lister = Flaky(build_board_lister(lister=adapters))
        self.catalog = SqlPostingCatalog(factory, clock=lambda: self.now)
        self.state = state
        self.loop = CrawlLoop(
            store=self.store,
            queue=state.queue,
            lock=state.lock,
            lister=self.lister,
            catalog=self.catalog,
            normalizer=DictPostingNormalizer(),
            schedule=SCHEDULE,
            lease_seconds=60,
            clock=lambda: self.now,
            seen_sets=state.seen,
        )
        self.crawls = 0

    async def crawl(self, *, failing: bool = False):
        if self.crawls:
            self.now += STEP
        self.crawls += 1
        self.lister.down = failing
        self.board.reset()
        return await self.loop.crawl(self.registered.id)

    def rows(self) -> dict[str, JobPostingModel]:
        session = self.factory()
        try:
            rows = session.query(JobPostingModel).all()
            for row in rows:
                session.expunge(row)
            return {row.source_job_id: row for row in rows}
        finally:
            session.close()

    def events(self, event_type: PostingEventType) -> list[OutboxEventModel]:
        session = self.factory()
        try:
            return (
                session.query(OutboxEventModel)
                .filter(OutboxEventModel.type == event_type.value)
                .all()
            )
        finally:
            session.close()


def ids(*numbers: int) -> set[str]:
    return {f"acme:{number}" for number in numbers}


# --- Incremental fetch -------------------------------------------------------------


async def test_a_second_crawl_of_an_unchanged_board_makes_one_list_request_and_no_detail_request(
    factory, state
):
    board = GreenhouseBoard()
    rig = Rig(factory, state, board)

    first = await rig.crawl()
    # Nothing known yet: one list request, with every posting's content.
    assert (board.lists, board.content_lists, board.details) == (1, 1, 0)
    assert (first.outcome, first.created, first.listed) == (CRAWLED, 3, 3)

    second = await rig.crawl()

    assert (board.lists, board.details) == (1, 0)
    assert board.content_lists == 0, "the list was read without content"
    assert (second.outcome, second.postings, second.created, second.listed) == (CRAWLED, 0, 0, 3)
    rows = rig.rows()
    assert set(rows) == ids(1001, 1002, 1003)
    assert {row.last_seen_at for row in rows.values()} == {rig.now}
    if state.seen is not None:
        # The seen-set lives on Redis, and matches its Postgres mirror.
        cached = await state.seen.load(rig.registered.id)
        mirrored = await rig.catalog.known("greenhouse", "acme")
        assert cached is not None and cached.seen == mirrored.seen
        assert set(cached.seen) == ids(1001, 1002, 1003)


async def test_only_a_new_or_changed_posting_is_fetched(factory, state):
    board = GreenhouseBoard()
    rig = Rig(factory, state, board)
    await rig.crawl()

    board.edit(1002, "Python, Postgres and Kafka.")
    board.add(1004, "Data Engineer", "Spark and Python.")
    outcome = await rig.crawl()

    assert (board.lists, board.content_lists, board.details) == (1, 0, 2)
    assert (outcome.postings, outcome.created, outcome.changed, outcome.listed) == (2, 1, 1, 4)


async def test_a_board_answering_304_is_one_request_and_keeps_its_postings_seen(factory, state):
    board = GreenhouseBoard(etags=True)
    rig = Rig(factory, state, board)
    await rig.crawl()
    session = factory()
    assert session.get(JobBoardModel, rig.registered.id).etag == f'"g{board.generation}"'
    session.close()

    outcome = await rig.crawl()

    assert (board.lists, board.not_modified, board.details) == (1, 1, 0)
    assert (outcome.outcome, outcome.listed) == (CRAWLED, 3)
    assert {row.last_seen_at for row in rig.rows().values()} == {rig.now}


async def test_a_workday_recrawl_fetches_no_detail_for_an_unchanged_search_entry():
    site = "acme.wd5.myworkdayjobs.com/Careers"
    details: list[str] = []
    listed = {"/job/Remote/Engineer_R1": "Engineer", "/job/Remote/Analyst_R2": "Analyst"}

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            postings = [
                {
                    "externalPath": path,
                    "title": title,
                    "postedOn": f"Posted {len(details)} Days Ago",
                }
                for path, title in listed.items()
            ]
            return httpx.Response(200, json={"total": len(postings), "jobPostings": postings})
        path = request.url.path.split("/Careers", 1)[1]
        details.append(path)
        if path not in listed and not path.endswith("Gone_R3"):
            return httpx.Response(404)
        title = listed.get(path, "Gone")
        return httpx.Response(
            200,
            json={
                "jobPostingInfo": {
                    "title": title,
                    "jobDescription": "<p>Python</p>",
                    "posted": path in listed,
                }
            },
        )

    http = ProviderHttp(
        "workday", client=httpx.AsyncClient(transport=httpx.MockTransport(handler)), min_interval=0
    )
    first = await workday.list_site(http, site, "Acme", queries=["engineer"])
    assert len(details) == 2 and len(first.postings) == 2 and not first.complete

    known = KnownPostings(
        seen={
            **{key: SeenPosting(version=version) for key, version in first.listed.items()},
            f"{site}:/job/Remote/Gone_R3": SeenPosting(version="old"),
        }
    )
    details.clear()
    second = await workday.list_site(http, site, "Acme", queries=["engineer"], known=known)

    # The two listed entries did not change (only `postedOn` moved): no
    # detail for them. The known posting the search missed is re-checked,
    # and found taken down.
    assert details == ["/job/Remote/Gone_R3"]
    assert second.postings == ()
    assert set(second.listed) == set(first.listed)
    assert second.gone == (f"{site}:/job/Remote/Gone_R3",)


# --- Identity and content versions -------------------------------------------------


async def test_an_edited_description_updates_the_row_and_bumps_its_content_version(factory, state):
    board = GreenhouseBoard()
    rig = Rig(factory, state, board)
    await rig.crawl()
    before = rig.rows()["acme:1002"]

    board.edit(1002, "Python and Postgres, team 1. Now with a typo fixed.")
    outcome = await rig.crawl()

    rows = rig.rows()
    assert len(rows) == 3
    after = rows["acme:1002"]
    assert after.id == before.id and after.dedupe_key == before.dedupe_key
    assert (before.content_version, after.content_version) == (1, 2)
    assert after.content_hash != before.content_hash
    assert "typo fixed" in after.normalized_json["description"]
    assert (outcome.created, outcome.changed) == (0, 1)
    (changed,) = rig.events(PostingEventType.CHANGED)
    assert changed.payload_json["envelope"]["payload"]["job_posting_id"] == str(after.id)
    assert changed.payload_json["envelope"]["payload"]["content_version"] == 2
    assert {row.content_version for key, row in rows.items() if key != "acme:1002"} == {1}


async def test_recording_new_content_for_a_known_posting_versions_it_instead_of_adding_a_row(
    factory,
):
    catalog = SqlPostingCatalog(factory)
    normalize = DictPostingNormalizer().normalize
    original = normalize(fakes.raw_posting(board_token="acme"))
    edited = normalize(
        fakes.raw_posting(board_token="acme", description="We need python, postgres and go.")
    )

    (first,) = await catalog.record([original])
    (again,) = await catalog.record([original])
    (second,) = await catalog.record([edited])
    (replayed,) = await catalog.record([edited])

    assert first.created and not again.changed
    assert second.job_posting_id == first.job_posting_id and second.changed
    assert (second.content_version, replayed.content_version, replayed.changed) == (2, 2, False)
    session = factory()
    assert session.query(JobPostingModel).count() == 1
    types = [
        row.type for row in session.query(OutboxEventModel).order_by(OutboxEventModel.created_at)
    ]
    session.close()
    assert types == [PostingEventType.DISCOVERED.value, PostingEventType.CHANGED.value]


async def test_the_same_role_on_two_boards_is_two_rows_linked_as_cross_posts(factory):
    catalog = SqlPostingCatalog(factory)
    normalize = DictPostingNormalizer().normalize
    on_greenhouse = normalize(
        RawPosting(
            provider="greenhouse",
            payload={**fakes.raw_posting().payload, "id": "acme:1", "board_token": "acme"},
        )
    )
    on_lever = normalize(
        RawPosting(
            provider="lever",
            payload={
                **fakes.raw_posting().payload,
                "id": "acme:x",
                "site": "acme",
                "description": "Different words, same job.",
            },
        )
    )
    unrelated = normalize(fakes.raw_posting(id="other", title="Florist", board_token="acme"))

    a, b, c = await catalog.record([on_greenhouse, on_lever, unrelated])

    assert len({a.job_posting_id, b.job_posting_id, c.job_posting_id}) == 3
    assert catalog.cross_posts(a.job_posting_id) == [b.job_posting_id]
    assert catalog.cross_posts(c.job_posting_id) == []


# --- Lifecycle ---------------------------------------------------------------------


async def test_a_posting_missing_from_two_successful_crawls_is_closed_and_a_failed_crawl_never_counts(
    factory, state
):
    board = GreenhouseBoard()
    rig = Rig(factory, state, board)
    await rig.crawl()
    board.remove(1003)

    # Missing once: still open.
    await rig.crawl()
    row = rig.rows()["acme:1003"]
    assert (row.closed_at, row.missed_crawls) == (None, 1)

    # A failed crawl says nothing about what the board lists.
    failed = await rig.crawl(failing=True)
    assert failed.outcome == FAILED
    row = rig.rows()["acme:1003"]
    assert (row.closed_at, row.missed_crawls) == (None, 1)
    assert rig.events(PostingEventType.CLOSED) == []

    # Missing from a second successful crawl: closed.
    await rig.crawl()
    rows = rig.rows()
    assert rows["acme:1003"].closed_at == rig.now
    assert all(rows[key].closed_at is None for key in ids(1001, 1002))
    (closed,) = rig.events(PostingEventType.CLOSED)
    assert closed.payload_json["envelope"]["subject_ref"] == f"job_posting:{rows['acme:1003'].id}"

    # A closed posting is no longer a candidate for a Job Search run.
    found = await SqlPostingStore(factory, clock=lambda: rig.now).recent(fakes.profile(), limit=10)
    assert "acme:1003" not in {raw.payload["id"] for raw in found}


async def test_a_posting_missing_from_one_crawl_only_stays_open(factory, state):
    board = GreenhouseBoard()
    rig = Rig(factory, state, board)
    await rig.crawl()
    removed = dict(board.jobs[1003])

    board.remove(1003)
    await rig.crawl()
    board.jobs[1003] = removed
    board.generation += 1
    await rig.crawl()
    await rig.crawl()

    row = rig.rows()["acme:1003"]
    assert (row.closed_at, row.missed_crawls, row.last_seen_at) == (None, 0, rig.now)
    assert rig.events(PostingEventType.CLOSED) == []


async def test_a_closed_posting_that_reappears_is_reopened(factory, state):
    board = GreenhouseBoard()
    rig = Rig(factory, state, board)
    await rig.crawl()
    removed = dict(board.jobs[1003])
    board.remove(1003)
    await rig.crawl()
    await rig.crawl()
    closed = rig.rows()["acme:1003"]
    assert closed.closed_at is not None

    board.jobs[1003] = removed
    board.generation += 1
    outcome = await rig.crawl()

    reopened = rig.rows()["acme:1003"]
    assert reopened.id == closed.id
    assert (reopened.closed_at, reopened.missed_crawls, reopened.last_seen_at) == (None, 0, rig.now)
    assert outcome.reopened == 1 and outcome.created == 0
    (event,) = rig.events(PostingEventType.REOPENED)
    assert event.payload_json["envelope"]["payload"]["job_posting_id"] == str(closed.id)


async def test_a_crawl_stages_one_discovered_event_per_new_posting_and_none_on_a_replay(
    factory, state
):
    board = GreenhouseBoard()
    rig = Rig(factory, state, board)
    await rig.crawl()
    await rig.crawl()

    events = rig.events(PostingEventType.DISCOVERED)
    assert len(events) == 3
    assert {event.payload_json["envelope"]["source"] for event in events} == {"job_catalog"}
    assert {event.payload_json["envelope"]["payload"]["board"] for event in events} == {"acme"}


# --- Retention ---------------------------------------------------------------------


def _posting(session, key: str, *, closed_days_ago: int | None, now: datetime) -> JobPostingModel:
    row = JobPostingModel(
        source="greenhouse",
        source_job_id=f"acme:{key}",
        board="acme",
        title=f"Role {key}",
        company="Acme",
        description_hash="0" * 64,
        dedupe_key=posting_identity_key("greenhouse", "acme", f"acme:{key}"),
        closed_at=None if closed_days_ago is None else now - timedelta(days=closed_days_ago),
    )
    session.add(row)
    session.flush()
    return row


def test_retention_removes_old_closed_postings_no_application_references(factory):
    now = T0
    session = factory()
    user = UserModel(display_name="tester")
    session.add(user)
    old_closed = _posting(session, "old", closed_days_ago=90, now=now)
    applied = _posting(session, "applied", closed_days_ago=400, now=now)
    recent = _posting(session, "recent", closed_days_ago=5, now=now)
    still_open = _posting(session, "open", closed_days_ago=None, now=now)
    session.add(ApplicationModel(job_posting_id=applied.id, user_id=user.id))
    ids_by_key = {
        "old": old_closed.id,
        "applied": applied.id,
        "recent": recent.id,
        "open": still_open.id,
    }
    session.commit()
    session.close()

    policy = RetentionPolicy({RetentionClass.CLOSED_POSTINGS: 30})
    report = RetentionSweeper(factory, policy, clock=lambda: now).sweep()

    assert report.removed[RetentionClass.CLOSED_POSTINGS]["job_postings"] == 1
    session = factory()
    remaining = {row.id for row in session.query(JobPostingModel)}
    session.close()
    assert remaining == {ids_by_key["applied"], ids_by_key["recent"], ids_by_key["open"]}
    # Idempotent: nothing more is due.
    assert RetentionSweeper(factory, policy, clock=lambda: now).sweep().total == 0


def test_closed_posting_retention_is_on_by_default():
    assert RetentionPolicy().cutoff(RetentionClass.CLOSED_POSTINGS, T0) == T0 - timedelta(days=30)


# --- The migration -----------------------------------------------------------------


def _migration():
    path = ROOT / "migrations/versions/202612070001_add_posting_lifecycle_and_identity.py"
    spec = importlib.util.spec_from_file_location("posting_lifecycle_migration", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_migration_rekeys_postings_and_preserves_every_application_link(factory):
    """Rows as the old content-keyed catalog left them, re-keyed by identity.

    - `acme:1` was stored twice (a typo fix minted a second row); each copy
      has an application from a different user: merged, both applications
      now on the survivor.
    - `acme:2` was stored twice and the *same* user applied to both: the
      second copy cannot be merged without dropping a link, so it is kept,
      closed, under a legacy key.
    - `acme:3` was stored twice with no application: merged, its duplicate's
      embedding dropped.
    """
    session = factory()
    users = [UserModel(display_name=f"user {n}") for n in range(3)]
    session.add_all(users)

    def legacy(source_job_id: str, text: str, *, seen_days_ago: int) -> JobPostingModel:
        row = JobPostingModel(
            source="greenhouse",
            source_job_id=source_job_id,
            title="Backend Engineer",
            company="Acme",
            location="Remote",
            raw_json={"id": source_job_id, "board_token": "acme", "description": text},
            normalized_json={},
            description_hash=text.ljust(64, "0")[:64],
            dedupe_key=f"acme|backend engineer|{uuid4().hex}",
            last_seen_at=T0 - timedelta(days=seen_days_ago),
            discovered_at=T0 - timedelta(days=30),
        )
        session.add(row)
        session.flush()
        return row

    one_a, one_b = legacy("acme:1", "teh", seen_days_ago=3), legacy(
        "acme:1", "the", seen_days_ago=1
    )
    two_a, two_b = legacy("acme:2", "foo", seen_days_ago=3), legacy(
        "acme:2", "bar", seen_days_ago=1
    )
    three_a, _ = legacy("acme:3", "x", seen_days_ago=2), legacy("acme:3", "y", seen_days_ago=1)
    applications = [
        ApplicationModel(job_posting_id=one_a.id, user_id=users[0].id),
        ApplicationModel(job_posting_id=one_b.id, user_id=users[1].id),
        ApplicationModel(job_posting_id=two_a.id, user_id=users[2].id),
        ApplicationModel(job_posting_id=two_b.id, user_id=users[2].id),
    ]
    session.add_all(applications)
    session.add(
        JobPostingEmbeddingModel(
            job_posting_id=three_a.id, embedding=[0.0] * 768, embedding_model="m"
        )
    )
    three_a_id = three_a.id
    session.commit()
    application_ids = [application.id for application in applications]
    session.close()

    module = _migration()
    with factory.kw["bind"].begin() as conn:
        counts = module.rekey_postings(conn, now=T0)
    with factory.kw["bind"].begin() as conn:
        assert module.rekey_postings(conn, now=T0) == {
            "rekeyed": 3,
            "merged": 0,
            "kept_legacy": 0,
            "applications_moved": 0,
        }

    assert counts == {"rekeyed": 3, "merged": 2, "kept_legacy": 1, "applications_moved": 1}
    session = factory()
    postings = {row.id: row for row in session.query(JobPostingModel)}
    links = {
        application.id: application.job_posting_id
        for application in session.query(ApplicationModel)
    }
    embeddings = session.query(JobPostingEmbeddingModel).count()
    session.close()

    # Every application still exists and points at a posting that exists.
    assert set(links) == set(application_ids)
    assert all(posting_id in postings for posting_id in links.values())
    # acme:1 -- one row, both users' applications on it, two content versions.
    survivor_one = postings[links[application_ids[0]]]
    assert links[application_ids[1]] == survivor_one.id
    assert survivor_one.dedupe_key == posting_identity_key("greenhouse", "acme", "acme:1")
    assert (survivor_one.board, survivor_one.content_version) == ("acme", 2)
    assert survivor_one.last_seen_at == T0 - timedelta(days=1)
    # acme:2 -- both rows stay, each keeping its own application.
    assert links[application_ids[2]] != links[application_ids[3]]
    kept = [postings[links[application_ids[k]]] for k in (2, 3)]
    assert sorted(row.dedupe_key.startswith("legacy:") for row in kept) == [False, True]
    assert all(row.closed_at == T0 for row in kept if row.dedupe_key.startswith("legacy:"))
    # acme:3 -- one row; the merged copy's embedding went with it.
    assert [row.source_job_id for row in postings.values()].count("acme:3") == 1
    assert embeddings == (1 if three_a_id in postings else 0)
    # All three now share a cross-post key: same employer, title and place.
    assert len({row.cross_post_key for row in postings.values()}) == 1

    # A crawl of acme:1 now lands on the survivor, not on a new row.
    crawled = DictPostingNormalizer().normalize(
        RawPosting(
            provider="greenhouse",
            payload={
                "id": "acme:1",
                "board_token": "acme",
                "title": "Backend Engineer",
                "company": "Acme",
            },
        )
    )
    assert crawled.posting_key == survivor_one.dedupe_key


def test_a_failed_or_not_found_listing_is_never_reconciled(factory):
    """The crawl loop only reconciles an `OK` listing; a `NOT_FOUND` board closes nothing."""

    class Gone:
        async def list_board(self, board, *, queries=(), known=None):
            return BoardListing(CrawlStatus.NOT_FOUND)

    class Catalog(SqlPostingCatalog):
        reconciled = 0

        async def reconcile(self, *args, **kwargs):
            Catalog.reconciled += 1
            return await super().reconcile(*args, **kwargs)

    store = SqlJobBoardStore(factory, clock=lambda: T0)
    board = store.create(
        provider=BoardProvider.GREENHOUSE,
        token="gone",
        company="Gone",
        added_by="test",
        crawl_interval_seconds=INTERVAL,
    )
    state = local_discovery_state()
    loop = CrawlLoop(
        store=store,
        queue=state.queue,
        lock=state.lock,
        lister=Gone(),
        catalog=Catalog(factory),
        normalizer=DictPostingNormalizer(),
        schedule=SCHEDULE,
        clock=lambda: T0,
    )

    import asyncio

    outcome = asyncio.run(loop.crawl(board.id))

    assert outcome.status is CrawlStatus.NOT_FOUND
    assert Catalog.reconciled == 0
