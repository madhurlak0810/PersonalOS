"""Tracked alignment: posting matches kept over time, similarity, the digest.

The acceptance criteria of the tracked-alignment issue:

- A new matching posting appears in `GET /v1/postings/matches` once its
  `posting.discovered` event is delivered -- the delivery that follows the
  crawl that stored it -- with the evidence ids it cites.
- Re-delivering the same posting event produces one match row; changing the
  candidate's evidence re-scores the affected postings once.
- An unchanged posting is not re-scored.
- With no assessor model configured, the similarity feature changes the
  ranking and reports the chunks that drove it.
- The daily digest lists only matches new since the last digest, and
  triggers no approval.
- One actor cannot read another actor's matches.

Postings are written by the catalog the crawl writes through
(`SqlPostingCatalog.observe`), which stages the `posting.*` events in the
outbox; the dispatcher delivers them to `PostingMatchHandler`. The matcher is
the real `HybridJobMatcher` on the `rules` configuration (its assessor
declines) with similarity over the deterministic hashing embedder.
"""

import asyncio
from datetime import datetime, timedelta
from typing import Any
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from apps.api.main import create_app
from apps.api.routes.postings import get_posting_match_store
from apps.worker.event_routing import (
    POSTING_MATCH_CONSUMER,
    POSTING_MATCH_EVENTS,
    PostingMatchHandler,
)
from apps.worker.outbox_dispatcher import OutboxDispatcher
from personalos.bootstrap import read_stored_posting
from personalos.domain.discovery import PostingEventType
from personalos.domain.events import ENVELOPE_KEY, EventEnvelope
from personalos.domain.job_search import (
    JobMatch,
    NormalizedPosting,
    Recommendation,
    SearchProfile,
)
from personalos.domain.posting_matches import (
    NO_EVIDENCE_VERSION,
    POSTINGS_MATCHED_EVENT,
    evidence_version,
)
from personalos.domain.search_profiles import CandidateProfileInput
from personalos.graphs.job_search import hard_filter_reason
from personalos.models.embedding import HASHING_EMBEDDER_MODEL, HashingEmbedder, PrivacyTier
from personalos.models.gateway import DecliningSemanticAssessor
from personalos.persistence.event_inbox import IdempotentConsumer
from personalos.persistence.event_outbox import EventOutbox
from personalos.persistence.evidence import SqlEvidenceSource
from personalos.persistence.job_postings import SqlPostingCatalog
from personalos.persistence.models import (
    ApprovalModel,
    Base,
    EvidenceChunkModel,
    JobPostingEmbeddingModel,
    OutboxEventModel,
    PolicyDecisionModel,
    PostingMatchModel,
)
from personalos.persistence.posting_matches import SqlPostingMatchStore, SqlPostingVectors
from personalos.persistence.search_profiles import SqlSearchProfileStore
from personalos.retrieval.job_matching import SIMILARITY, HybridJobMatcher
from personalos.retrieval.posting_matches import (
    CatalogEvidenceSimilarity,
    CloudEmbedderRefused,
    MatchTracker,
    TrackedMatchScorer,
)
from tests.fixtures.auth import bearer, install_test_auth, owner_id

T0 = datetime(2026, 12, 8, 9, 0)
#: A board's crawl interval: the bound on how late a new posting may show up.
CRAWL_INTERVAL = timedelta(hours=6)
ALICE, BOB = "alice", "bob"

PYTHON_ROLE = "Requirements: Python, PostgreSQL and Kubernetes experience."
ALICE_EVIDENCE = (
    "Built Python services on PostgreSQL for a payments platform.",
    "Designed event-driven billing pipelines and ledger reconciliation for payments.",
)


class Clock:
    def __init__(self, now: datetime = T0):
        self.now = now

    def __call__(self) -> datetime:
        return self.now

    def advance(self, delta: timedelta) -> None:
        self.now += delta


class CountingMatcher(HybridJobMatcher):
    """`HybridJobMatcher`, counting the postings it actually scores."""

    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.scored: list[str] = []

    async def match(self, posting: NormalizedPosting, profile: SearchProfile) -> JobMatch:
        self.scored.append(posting.posting_key)
        return await super().match(posting, profile)


@pytest.fixture
def factory(tmp_path) -> sessionmaker:
    engine = create_engine(f"sqlite:///{tmp_path / 'matches.db'}", connect_args={"timeout": 30})
    Base.metadata.create_all(engine)
    yield sessionmaker(autocommit=False, autoflush=False, bind=engine)
    engine.dispose()


@pytest.fixture
def clock() -> Clock:
    return Clock()


def build_matcher(factory, *, similarity: bool = True) -> CountingMatcher:
    """The `rules` configuration: the assessor declines, so similarity takes part."""
    return CountingMatcher(
        evidence_source=SqlEvidenceSource(factory),
        assessor=DecliningSemanticAssessor(),
        similarity=(
            CatalogEvidenceSimilarity(HashingEmbedder(), SqlPostingVectors(factory))
            if similarity
            else None
        ),
    )


class World:
    """One database with the catalog, the match store, the consumer and the API."""

    def __init__(self, factory, clock: Clock, matcher: CountingMatcher | None = None):
        self.factory = factory
        self.clock = clock
        self.catalog = SqlPostingCatalog(factory, clock=clock)
        self.store = SqlPostingMatchStore(factory, clock=clock)
        self.matcher = matcher or build_matcher(factory)
        self.tracker = MatchTracker(
            self.store,
            self.matcher,
            read_posting=read_stored_posting,
            hard_filter=hard_filter_reason,
            clock=clock,
        )
        self.handler = PostingMatchHandler(
            IdempotentConsumer(factory, POSTING_MATCH_CONSUMER), self.tracker, self.store
        )
        self.profiles = SqlSearchProfileStore(factory)

    # --- Setup -----------------------------------------------------------------

    def profile(self, actor: str, **fields: Any) -> UUID:
        user_id = owner_id(actor)
        fields.setdefault("target_roles", ["Backend Engineer"])
        self.profiles.create(user_id, CandidateProfileInput(**fields), display_name=actor)
        return user_id

    def evidence(self, actor: str, *texts: str, source_ref: str = "resume.md") -> list[str]:
        embedder = HashingEmbedder()
        session = self.factory()
        try:
            start = (
                session.query(EvidenceChunkModel)
                .filter(EvidenceChunkModel.user_id == owner_id(actor))
                .count()
            )
            ids = []
            for offset, text in enumerate(texts):
                chunk = EvidenceChunkModel(
                    id=uuid4(),
                    user_id=owner_id(actor),
                    source_type="resume",
                    source_ref=source_ref,
                    chunk_text=text,
                    chunk_index=start + offset,
                    embedding=embedder.vector(text),
                    embedding_model=HASHING_EMBEDDER_MODEL,
                    embedding_version="1",
                )
                session.add(chunk)
                ids.append(str(chunk.id))
            session.commit()
            return ids
        finally:
            session.close()

    def crawl(self, *postings: dict[str, Any]) -> list[UUID]:
        """What a crawl writes: the postings, observed now, with their events staged."""
        normalized = [
            read_stored_posting("greenhouse", {"board": "acme", "company": "Acme", **payload})
            for payload in postings
        ]
        persisted = asyncio.run(self.catalog.observe(normalized, seen_at=self.clock()))
        return [item.job_posting_id for item in persisted]

    def deliver(self) -> int:
        """Deliver every outbox event, as the worker's dispatcher does."""
        dispatcher = OutboxDispatcher(
            EventOutbox(self.factory, clock=self.clock),
            dict.fromkeys(POSTING_MATCH_EVENTS, self.handler),
        )
        return asyncio.run(dispatcher.drain())

    # --- Reading ----------------------------------------------------------------

    def rows(self, **filters: Any) -> list[PostingMatchModel]:
        session = self.factory()
        try:
            query = session.query(PostingMatchModel)
            for name, value in filters.items():
                query = query.filter(getattr(PostingMatchModel, name) == value)
            return query.all()
        finally:
            session.close()

    def api(self, actor: str) -> TestClient:
        app = create_app()
        app.dependency_overrides[get_posting_match_store] = lambda: SqlPostingMatchStore(
            self.factory, clock=self.clock
        )
        return TestClient(install_test_auth(app), headers=bearer(actor))

    def outbox(self, event_type: str) -> list[OutboxEventModel]:
        session = self.factory()
        try:
            return (
                session.query(OutboxEventModel)
                .filter(OutboxEventModel.type == event_type)
                .order_by(OutboxEventModel.created_at)
                .all()
            )
        finally:
            session.close()

    def envelope(self, event_type: str) -> EventEnvelope:
        """The one staged event of `event_type`, as a consumer receives it."""
        (row,) = self.outbox(event_type)
        return EventEnvelope.model_validate(row.payload_json[ENVELOPE_KEY])


def posting(job_id: str, title: str = "Backend Engineer", **fields: Any) -> dict[str, Any]:
    return {"id": job_id, "title": title, "description": PYTHON_ROLE, **fields}


@pytest.fixture
def world(factory, clock) -> World:
    return World(factory, clock)


# --- A new posting shows up, with its evidence ---------------------------------------


def test_a_new_matching_posting_appears_in_the_listing_with_cited_evidence(world):
    world.profile(ALICE)
    chunk_ids = world.evidence(ALICE, *ALICE_EVIDENCE)

    (posting_id,) = world.crawl(posting("1001"))
    assert world.deliver() == 1

    response = world.api(ALICE).get("/v1/postings/matches")
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["total"] == 1
    (match,) = body["matches"]
    assert match["job_posting_id"] == str(posting_id)
    assert match["state"] == "open"
    # Scored by the delivery right after the crawl: well inside one interval.
    assert datetime.fromisoformat(match["scored_at"]) - T0 < CRAWL_INTERVAL

    covered = {item["requirement"]: item["evidence_id"] for item in match["matched_requirements"]}
    assert set(covered) == {"python", "postgresql"}
    assert set(covered.values()) <= set(chunk_ids)
    assert [item["requirement"] for item in match["missing_requirements"]] == ["kubernetes"]
    # Every cited chunk is listed once, with its source and an excerpt.
    cited = {item["evidence_id"]: item for item in match["evidence"]}
    assert set(covered.values()) <= set(cited)
    assert all(item["source_ref"] == "resume.md" and item["excerpt"] for item in cited.values())


def test_a_posting_outside_the_profile_is_not_matched(world):
    world.profile(ALICE, excluded_companies=["Acme"])
    world.evidence(ALICE, *ALICE_EVIDENCE)
    world.crawl(posting("1001"))
    world.deliver()
    assert world.rows() == []
    assert world.matcher.scored == []


# --- Idempotence and re-scoring ----------------------------------------------------


def test_redelivering_the_same_posting_event_produces_one_match_row(world):
    world.profile(ALICE)
    world.evidence(ALICE, *ALICE_EVIDENCE)
    world.crawl(posting("1001"))
    envelope = world.envelope(PostingEventType.DISCOVERED.value)

    first = asyncio.run(world.handler(envelope))
    again = asyncio.run(world.handler(envelope))

    assert first.applied and not again.applied
    assert len(world.rows()) == 1
    assert len(world.matcher.scored) == 1


def test_changing_the_evidence_rescores_each_affected_posting_once(world, clock):
    user_id = world.profile(ALICE)
    world.evidence(ALICE, ALICE_EVIDENCE[0])
    world.crawl(posting("1001"), posting("1002", title="Senior Backend Engineer"))
    world.deliver()
    before = world.store.evidence_version(user_id)
    assert len(world.rows(current=True)) == 2
    assert len(world.matcher.scored) == 2

    # The resume grows a chunk: a new evidence version.
    clock.advance(timedelta(hours=1))
    world.evidence(ALICE, "Ran Kubernetes clusters for the payments platform.")
    after = world.store.evidence_version(user_id)
    assert after != before

    report = asyncio.run(world.tracker.refresh())
    assert report.scored == 2
    assert len(world.matcher.scored) == 4
    current = world.rows(current=True)
    assert {row.evidence_version for row in current} == {after}
    # The old matches are kept, no longer current.
    assert {row.evidence_version for row in world.rows(current=False)} == {before}
    # Kubernetes is covered now.
    assert all(
        "kubernetes" in {item["requirement"] for item in row.matched_requirements}
        for row in current
    )

    # Once: a second pass finds nothing stale.
    assert asyncio.run(world.tracker.refresh()).scored == 0
    assert len(world.matcher.scored) == 4
    assert len(world.rows()) == 4


def test_an_unchanged_posting_is_not_rescored(world, clock):
    world.profile(ALICE)
    world.evidence(ALICE, *ALICE_EVIDENCE)
    (posting_id,) = world.crawl(posting("1001"))
    world.deliver()
    assert len(world.matcher.scored) == 1

    # Crawled again, unchanged: no event, and the refresh leaves it alone.
    clock.advance(CRAWL_INTERVAL)
    world.crawl(posting("1001"))
    assert world.deliver() == 0
    assert asyncio.run(world.tracker.refresh()).scored == 0

    # Even an event about it (a replayed change, a reopening) scores nothing
    # while its content and the inputs are what the match was scored from.
    stray = EventEnvelope(
        type=PostingEventType.CHANGED.value,
        source="job_catalog",
        occurred_at=clock(),
        subject_ref=f"job_posting:{posting_id}",
        dedupe_key=f"posting.changed:{posting_id}:replayed",
        payload={"job_posting_id": str(posting_id)},
    )
    assert asyncio.run(world.handler(stray)).applied
    assert len(world.matcher.scored) == 1
    assert len(world.rows()) == 1


def test_a_changed_posting_is_rescored_in_place(world, clock):
    world.profile(ALICE)
    world.evidence(ALICE, *ALICE_EVIDENCE)
    world.crawl(posting("1001"))
    world.deliver()
    (row,) = world.rows()

    clock.advance(CRAWL_INTERVAL)
    world.crawl(posting("1001", description="Requirements: Python and Go."))
    assert world.deliver() == 1

    (after,) = world.rows()
    assert after.id == row.id
    assert after.content_hash != row.content_hash
    assert after.content_version == 2
    assert {item["requirement"] for item in after.missing_requirements} == {"go"}
    assert len(world.matcher.scored) == 2


def test_a_new_scorer_version_rescores_rather_than_overwriting(factory, clock):
    first = World(factory, clock)
    first.profile(ALICE)
    first.evidence(ALICE, *ALICE_EVIDENCE)
    first.crawl(posting("1001"))
    first.deliver()

    # The same matcher with other weights is another scorer version.
    from personalos.retrieval.job_matching import ScoringConfig

    tuned = CountingMatcher(
        evidence_source=SqlEvidenceSource(factory),
        assessor=DecliningSemanticAssessor(),
        similarity=CatalogEvidenceSimilarity(HashingEmbedder(), SqlPostingVectors(factory)),
        config=ScoringConfig(similarity_share=0.25),
    )
    assert tuned.version != first.matcher.version
    second = World(factory, clock, tuned)
    assert asyncio.run(second.tracker.refresh()).scored == 1
    versions = {row.scorer_version: row.current for row in second.rows()}
    assert versions == {first.matcher.version: False, tuned.version: True}


def test_a_closed_posting_marks_its_matches_closed(world, clock):
    world.profile(ALICE)
    world.evidence(ALICE, *ALICE_EVIDENCE)
    (posting_id,) = world.crawl(posting("1001"))
    world.deliver()

    closed = EventEnvelope(
        type=PostingEventType.CLOSED.value,
        source="job_catalog",
        occurred_at=clock(),
        subject_ref=f"job_posting:{posting_id}",
        dedupe_key=f"posting.closed:{posting_id}:{clock().isoformat()}",
        payload={"job_posting_id": str(posting_id)},
    )
    assert asyncio.run(world.handler(closed)).applied
    (row,) = world.rows()
    assert row.closed_at == clock()

    client = world.api(ALICE)
    assert client.get("/v1/postings/matches", params={"state": "open"}).json()["total"] == 0
    listed = client.get("/v1/postings/matches", params={"state": "closed"}).json()
    assert [item["state"] for item in listed["matches"]] == ["closed"]


# --- Similarity --------------------------------------------------------------------


def _ranking(matcher: HybridJobMatcher, postings: list[NormalizedPosting], profile):
    matches = [asyncio.run(matcher.match(item, profile)) for item in postings]
    ranked = sorted(matches, key=lambda match: (-match.score, match.dedupe_key))
    return ranked


def test_with_no_assessor_similarity_changes_the_ranking_and_reports_its_chunks(world):
    user_id = world.profile(ALICE)
    chunk_ids = world.evidence(ALICE, *ALICE_EVIDENCE)
    # Neither states a requirement the vocabulary knows, so keyword coverage
    # cannot tell them apart; only one reads like the candidate's record.
    aardvark = {
        "id": "2001",
        "company": "Aardvark",
        "title": "Backend Engineer",
        "description": "Care for the greenhouse plants and the irrigation schedules.",
    }
    zeta = {
        "id": "2002",
        "company": "Zeta",
        "title": "Backend Engineer",
        "description": "Own our billing pipelines and ledger reconciliation for payments.",
    }
    world.crawl(aardvark, zeta)
    postings = [
        read_stored_posting("greenhouse", {"board": "acme", **payload})
        for payload in (aardvark, zeta)
    ]
    profile = world.store.profile(user_id)

    without = _ranking(build_matcher(world.factory, similarity=False), postings, profile)
    with_similarity = _ranking(world.matcher, postings, profile)

    # Keyword fallback only: a tie, broken by key -- Aardvark first.
    assert without[0].score == without[1].score
    assert without[0].dedupe_key.startswith("aardvark")
    # Similarity breaks it the right way.
    assert with_similarity[0].dedupe_key.startswith("zeta")
    assert with_similarity[0].score > with_similarity[1].score

    best = with_similarity[0]
    assert SIMILARITY in best.components and best.weights[SIMILARITY] > 0
    assert abs(sum(best.weights.values()) - 1.0) < 1e-6
    drivers = [hit.evidence_id for hit in best.similarity_evidence]
    assert drivers and set(drivers) <= set(chunk_ids)
    # The billing chunk is the nearest.
    assert drivers[0] == chunk_ids[1]
    assert any("similarity" in reason and drivers[0] in reason for reason in best.reasons)
    best.ensure_grounded_in(set(chunk_ids))


def test_similarity_reuses_the_posting_vector_until_the_content_changes(world, clock):
    world.profile(ALICE)
    world.evidence(ALICE, *ALICE_EVIDENCE)
    (posting_id,) = world.crawl(posting("1001"))
    world.deliver()

    session = world.factory()
    try:
        (vector,) = session.query(JobPostingEmbeddingModel).all()
        first_hash = vector.content_hash
    finally:
        session.close()

    clock.advance(CRAWL_INTERVAL)
    world.crawl(posting("1001", description="Requirements: Python and Go."))
    world.deliver()
    session = world.factory()
    try:
        (vector,) = session.query(JobPostingEmbeddingModel).all()
        assert vector.job_posting_id == posting_id
        assert vector.content_hash != first_hash
    finally:
        session.close()


def test_a_candidate_without_embedded_evidence_gets_no_similarity_and_nothing_is_embedded(world):
    world.profile(ALICE)
    world.crawl(posting("1001"))
    world.deliver()
    (row,) = world.rows()
    assert SIMILARITY not in row.components
    assert row.evidence_version == NO_EVIDENCE_VERSION
    session = world.factory()
    try:
        assert session.query(JobPostingEmbeddingModel).count() == 0
    finally:
        session.close()


class _CloudEmbedder(HashingEmbedder):
    tier = PrivacyTier.CLOUD


def test_a_hosted_embedder_is_refused_unless_cloud_inference_is_allowed(factory):
    with pytest.raises(CloudEmbedderRefused):
        CatalogEvidenceSimilarity(_CloudEmbedder(), SqlPostingVectors(factory))
    allowed = CatalogEvidenceSimilarity(
        _CloudEmbedder(), SqlPostingVectors(factory), cloud_inference_allowed=True
    )
    assert allowed.space.startswith(HASHING_EMBEDDER_MODEL)


# --- The digest --------------------------------------------------------------------


def test_the_digest_lists_only_matches_new_since_the_last_one_and_needs_no_approval(world, clock):
    world.profile(ALICE)
    world.evidence(ALICE, *ALICE_EVIDENCE)
    world.crawl(posting("1001"), posting("1002", title="Senior Backend Engineer"))
    world.deliver()
    assert {row.recommendation for row in world.rows()} <= {"APPLY", "MAYBE"}

    (first,) = world.store.digest(min_interval=timedelta(days=1))
    assert first.since is None
    assert len(first.entries) == 2

    # Too soon for another, and nothing new anyway.
    clock.advance(timedelta(hours=1))
    assert world.store.digest(min_interval=timedelta(days=1)) == []

    # A day later, one new posting: only it is listed.
    clock.advance(timedelta(days=1))
    (new_id,) = world.crawl(posting("1003", title="Backend Engineer, Payments"))
    world.deliver()
    (second,) = world.store.digest(min_interval=timedelta(days=1))
    # Since the first digest, which was taken at T0.
    assert second.since == T0
    assert [entry.job_posting_id for entry in second.entries] == [new_id]

    # A re-score of an already-listed posting is not news.
    clock.advance(timedelta(days=1))
    world.evidence(ALICE, "Ran Kubernetes clusters.")
    asyncio.run(world.tracker.refresh())
    assert world.store.digest(min_interval=timedelta(days=1)) == []

    events = world.outbox(POSTINGS_MATCHED_EVENT)
    assert len(events) == 2
    payload = EventEnvelope.model_validate(events[1].payload_json[ENVELOPE_KEY]).payload
    assert [item["job_posting_id"] for item in payload["matches"]] == [str(new_id)]
    assert payload["user_id"] == str(owner_id(ALICE))
    # A read: no approval was asked for, and no policy decision was made.
    session = world.factory()
    try:
        assert session.query(ApprovalModel).count() == 0
        assert session.query(PolicyDecisionModel).count() == 0
    finally:
        session.close()


def test_the_digest_skips_matches_it_should_not_announce(world):
    world.profile(ALICE, excluded_keywords=["kubernetes"])
    world.profile(BOB, target_roles=["Gardener"])
    world.crawl(posting("1001"))
    world.deliver()
    assert world.store.digest() == []


# --- Scoping -----------------------------------------------------------------------


def test_one_actor_cannot_read_another_actors_matches(world):
    world.profile(ALICE)
    world.profile(BOB)
    alice_chunks = world.evidence(ALICE, *ALICE_EVIDENCE)
    bob_chunks = world.evidence(BOB, "Wrote Kubernetes operators in Go.")
    world.crawl(posting("1001"))
    world.deliver()
    assert len(world.rows()) == 2

    alice = world.api(ALICE).get("/v1/postings/matches").json()
    bob = world.api(BOB).get("/v1/postings/matches").json()
    assert alice["total"] == bob["total"] == 1
    assert alice["matches"][0]["match_id"] != bob["matches"][0]["match_id"]

    def cited(page):
        return {item["evidence_id"] for item in page["matches"][0]["evidence"]}

    assert cited(alice) <= set(alice_chunks)
    assert cited(bob) <= set(bob_chunks)
    assert not cited(bob) & set(alice_chunks)

    # Nobody else's matches by any filter.
    carol = world.api("carol").get("/v1/postings/matches", params={"company": "Acme"}).json()
    assert carol["total"] == 0


def test_the_listing_filters_and_pages(world, clock):
    world.profile(ALICE)
    world.evidence(ALICE, *ALICE_EVIDENCE)
    world.crawl(posting("1001"), posting("1002", title="Senior Backend Engineer"))
    clock.advance(timedelta(hours=2))
    world.crawl(posting("1003", title="Backend Engineer, Data"))
    world.deliver()
    client = world.api(ALICE)

    first = client.get("/v1/postings/matches", params={"limit": 2}).json()
    assert first["total"] == 3 and len(first["matches"]) == 2 and first["next_offset"] == 2
    rest = client.get("/v1/postings/matches", params={"limit": 2, "offset": 2}).json()
    assert len(rest["matches"]) == 1 and rest["next_offset"] is None

    assert client.get("/v1/postings/matches", params={"board": "acme"}).json()["total"] == 3
    assert client.get("/v1/postings/matches", params={"board": "other"}).json()["total"] == 0
    assert client.get("/v1/postings/matches", params={"company": "acme"}).json()["total"] == 3
    recs = {row.recommendation for row in world.rows()}
    for rec in Recommendation:
        listed = client.get("/v1/postings/matches", params={"recommendation": rec.value}).json()
        assert (listed["total"] > 0) == (rec.value in recs)
    assert client.get("/v1/postings/matches", params={"recommendation": "NOPE"}).status_code == 422


# --- Job Search runs -----------------------------------------------------------------


def test_a_job_search_run_reads_the_stored_match_instead_of_scoring_again(world):
    user_id = world.profile(ALICE)
    world.evidence(ALICE, *ALICE_EVIDENCE)
    world.crawl(posting("1001"))
    world.deliver()
    assert len(world.matcher.scored) == 1
    (row,) = world.rows()

    scorer = TrackedMatchScorer(world.matcher, world.store)
    profile = world.store.profile(user_id)
    stored = read_stored_posting(
        "greenhouse", {"board": "acme", "company": "Acme", **posting("1001")}
    )
    scored = asyncio.run(scorer.score(stored, profile))
    assert len(world.matcher.scored) == 1
    assert scored.match == JobMatch.model_validate(row.match_json)
    check = asyncio.run(scorer.check(scored, profile))
    assert check.grounded

    # A run whose profile carries an inline query scores on its own.
    queried = profile.model_copy(update={"keywords": ("payments",)})
    asyncio.run(scorer.score(stored, queried))
    assert len(world.matcher.scored) == 2
    assert len(world.rows()) == 1


def test_evidence_version_is_order_free_and_tracks_content():
    a = ("1", "m", "1")
    b = ("2", "m", "1")
    assert evidence_version([a, b]) == evidence_version([b, a])
    assert evidence_version([a]) != evidence_version([a, b])
    assert evidence_version([("1", "m", "2")]) != evidence_version([a])
    assert evidence_version([]) == NO_EVIDENCE_VERSION
