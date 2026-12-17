"""Tracked alignment: scoring stored postings against every candidate, once per input.

Three pieces sit on `personalos.persistence.posting_matches.SqlPostingMatchStore`:

- **`MatchTracker`** decides, for one stored posting and each candidate with
  a profile, whether there is anything to score: the posting must pass the
  candidate's recall filter (and the hard filter the composition root
  passes), and the candidate's current match for it must have been scored
  from other inputs -- profile, evidence or scorer version, extractor -- or
  other content. Only then does it call the matcher. `evaluate` is what the
  match consumer runs for `posting.discovered`, `posting.changed` and
  `posting.reopened`; `refresh` is the sweep that catches up on what no
  posting event announces -- new resume evidence, a new profile version, a
  new scorer -- and scores each stale match once.
- **`CatalogEvidenceSimilarity`** is the matcher's similarity feature: the
  posting's vector (embedded once per content and model, kept in
  `job_posting_embeddings`) against the candidate's evidence chunks, through
  pgvector. The candidate's evidence is never re-embedded or sent anywhere,
  and a hosted embedder is refused unless cloud inference is allowed.
- **`TrackedMatchScorer`** is what a Job Search run scores through: the match
  stored for the posting under the current inputs when there is one, the
  matcher otherwise (and the result is stored). Applying still goes through
  the run's approval interrupt; nothing here acts on a match.
"""

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Protocol
from uuid import UUID

from personalos.domain.discovery import DEFAULT_POSTING_WINDOW_DAYS, matches_profile
from personalos.domain.job_search import (
    EvidenceCheck,
    JobMatch,
    NormalizedPosting,
    ScoredPosting,
    SearchProfile,
    SimilarEvidence,
)
from personalos.domain.posting_matches import MatchInputs
from personalos.persistence.posting_matches import (
    CurrentMatch,
    MatchOutcome,
    SqlPostingMatchStore,
    SqlPostingVectors,
    StoredPosting,
)
from personalos.retrieval.artifact_prep import Embedder, retrieval_query

logger = logging.getLogger(__name__)

#: Turns a stored posting's provider and raw payload back into a posting, or
#: `None` when it no longer normalizes. The composition root passes the
#: graph's normalizer, so a posting is read the way a Job Search run reads it
#: (with the current requirement extractor).
PostingReader = Callable[[str, dict[str, Any]], NormalizedPosting | None]

#: Why a posting fails a candidate's hard constraints, or `None` if it passes
#: (`personalos.graphs.job_search.hard_filter_reason`).
HardFilter = Callable[[NormalizedPosting, SearchProfile], str | None]


class PostingMatcher(Protocol):
    """What tracked alignment needs of the matcher (`HybridJobMatcher`)."""

    @property
    def version(self) -> str:
        """The scorer version every match it produces is stored under."""
        ...

    async def match(self, posting: NormalizedPosting, profile: SearchProfile) -> JobMatch:
        """The scored, evidence-grounded match of one posting for one candidate."""
        ...

    async def score(self, posting: NormalizedPosting, profile: SearchProfile) -> ScoredPosting:
        """`CandidateScorer`."""
        ...

    async def check(self, scored: ScoredPosting, profile: SearchProfile) -> EvidenceCheck:
        """`EvidenceChecker`."""
        ...


@dataclass
class RefreshReport:
    """What one `MatchTracker.refresh` pass did."""

    candidates: int = 0
    postings: int = 0
    scored: int = 0
    retired: int = 0
    failed: int = 0

    def as_dict(self) -> dict[str, int]:
        """The counts, for the sweep's log line."""
        return {
            "candidates": self.candidates,
            "postings": self.postings,
            "scored": self.scored,
            "retired": self.retired,
            "failed": self.failed,
        }


@dataclass
class _Candidate:
    profile: SearchProfile
    evidence_version: str
    current: dict[UUID, CurrentMatch] = field(default_factory=dict)


class MatchTracker:
    """Scores stored postings against candidates, only where an input changed."""

    def __init__(
        self,
        store: SqlPostingMatchStore,
        matcher: PostingMatcher,
        *,
        read_posting: PostingReader,
        hard_filter: HardFilter | None = None,
        window_days: int = DEFAULT_POSTING_WINDOW_DAYS,
        clock: Callable[[], datetime] = datetime.utcnow,
    ):
        """Bind the store, the matcher and how a stored posting is read back."""
        if window_days < 1:
            raise ValueError("window_days must be at least 1")
        self.store = store
        self.matcher = matcher
        self.read_posting = read_posting
        self.hard_filter = hard_filter
        self.window = timedelta(days=window_days)
        self.clock = clock

    def inputs(self, profile: SearchProfile, evidence_version: str, posting: NormalizedPosting):
        """The `MatchInputs` a match of `posting` for this candidate is keyed by now."""
        return MatchInputs(
            profile_version=profile.profile_version,
            evidence_version=evidence_version,
            scorer_version=self.matcher.version,
            extractor_version=posting.extractor_version,
        )

    def is_candidate(
        self, posting: NormalizedPosting, raw: dict[str, Any], profile: SearchProfile
    ) -> bool:
        """Whether the posting is one this candidate's profile would search for at all."""
        if not matches_profile(raw or posting.model_dump(mode="json"), profile):
            return False
        return self.hard_filter is None or self.hard_filter(posting, profile) is None

    async def evaluate(self, job_posting_id: UUID) -> list[MatchOutcome]:
        """What to store for one posting, for every candidate. Writes nothing.

        Empty for a posting that is gone, closed or no longer normalizes. A
        candidate whose current match was scored from these same inputs and
        content gets no outcome: the posting is not scored again.
        """
        stored = self.store.posting(job_posting_id)
        if stored is None or stored.closed_at is not None:
            return []
        posting = self.read_posting(stored.source, stored.raw)
        if posting is None:
            return []
        outcomes: list[MatchOutcome] = []
        for profile in self.store.candidates():
            candidate = _Candidate(
                profile=profile, evidence_version=self.store.evidence_version(profile.user_id)
            )
            current = self.store.current(profile.user_id, job_posting_id)
            outcome = await self._evaluate_for(candidate, stored, posting, current)
            if outcome is not None:
                outcomes.append(outcome)
        return outcomes

    async def refresh(self) -> RefreshReport:
        """Re-score every stale match, and score recent postings nobody scored yet.

        For each candidate, each open posting listed within the window: the
        same decision `evaluate` makes. A match under the current inputs is
        left alone, so a second pass right after the first scores nothing.
        Each outcome is stored in its own transaction as it is made.
        """
        report = RefreshReport()
        postings: list[tuple[StoredPosting, NormalizedPosting]] = []
        for stored in self.store.recent_postings(self.clock() - self.window):
            posting = self.read_posting(stored.source, stored.raw)
            if posting is not None:
                postings.append((stored, posting))
        report.postings = len(postings)
        for profile in self.store.candidates():
            report.candidates += 1
            candidate = _Candidate(
                profile=profile,
                evidence_version=self.store.evidence_version(profile.user_id),
                current=self.store.current_matches(profile.user_id),
            )
            for stored, posting in postings:
                current = candidate.current.get(stored.job_posting_id)
                try:
                    outcome = await self._evaluate_for(candidate, stored, posting, current)
                except Exception:
                    report.failed += 1
                    logger.warning(
                        "could not score posting %s for user %s",
                        stored.job_posting_id,
                        profile.user_id,
                        exc_info=True,
                    )
                    continue
                if outcome is None:
                    continue
                if self.store.write([outcome]):
                    if outcome.match is None:
                        report.retired += 1
                    else:
                        report.scored += 1
                else:
                    report.failed += 1
        return report

    async def _evaluate_for(
        self,
        candidate: _Candidate,
        stored: StoredPosting,
        posting: NormalizedPosting,
        current: CurrentMatch | None,
    ) -> MatchOutcome | None:
        profile = candidate.profile
        inputs = self.inputs(profile, candidate.evidence_version, posting)
        if not self.is_candidate(posting, stored.raw, profile):
            if current is None:
                return None
            # The profile filters it out now: the old match stops being current.
            return MatchOutcome(
                user_id=profile.user_id, job_posting_id=stored.job_posting_id, inputs=inputs
            )
        if current is not None and current.is_current_for(inputs, posting.content_hash):
            return None
        match = await self.matcher.match(posting, profile)
        return MatchOutcome(
            user_id=profile.user_id,
            job_posting_id=stored.job_posting_id,
            inputs=inputs,
            content_hash=posting.content_hash,
            content_version=stored.content_version,
            match=match,
        )


class CloudEmbedderRefused(PermissionError):
    """A hosted embedder was offered to similarity while cloud inference is not allowed."""


class CatalogEvidenceSimilarity:
    """`EvidenceSimilarity` over stored vectors: the posting's against the candidate's chunks.

    The posting is embedded with the embedder its evidence was ingested with
    -- chunks under another model are not compared, since their vectors are
    not comparable -- once per content: the vector is kept in
    `job_posting_embeddings` with the posting's `content_hash`. Only posting
    text is ever embedded here; the candidate's chunks are read as vectors.
    """

    def __init__(
        self,
        embedder: Embedder,
        vectors: SqlPostingVectors,
        *,
        cloud_inference_allowed: bool = False,
    ):
        """Bind the embedder and the vector store; refuse a hosted embedder unless allowed."""
        tier = getattr(embedder, "tier", None)
        if str(getattr(tier, "value", tier)) == "cloud" and not cloud_inference_allowed:
            raise CloudEmbedderRefused(
                "match similarity will not use a hosted embedder while CLOUD_INFERENCE_ALLOWED "
                "is false"
            )
        self.embedder = embedder
        self.vectors = vectors
        self.space = f"{embedder.model}@{embedder.version}"

    async def nearest(
        self, posting: NormalizedPosting, user_id: UUID, *, top_k: int
    ) -> Sequence[SimilarEvidence]:
        """The candidate's `top_k` chunks nearest the posting, most similar first.

        Nothing is embedded for a candidate with no evidence under this
        embedder: there would be nothing to compare with.
        """
        if not self.vectors.has_evidence(user_id, model=self.embedder.model):
            return []
        vector = await self._posting_vector(posting)
        hits = self.vectors.nearest_evidence(
            user_id, vector, model=self.embedder.model, top_k=top_k
        )
        return [
            SimilarEvidence(
                evidence_id=evidence_id,
                evidence_type=source_type,
                similarity=round(max(-1.0, min(1.0, similarity)), 4),
            )
            for evidence_id, source_type, similarity in hits
        ]

    async def _posting_vector(self, posting: NormalizedPosting) -> list[float]:
        model, version = self.embedder.model, self.embedder.version
        key, content_hash = posting.posting_key, posting.content_hash
        vector = self.vectors.get(key, model=model, version=version, content_hash=content_hash)
        if vector is not None:
            return vector
        vector = await self.embedder.embed(retrieval_query(posting))
        self.vectors.put(key, vector, model=model, version=version, content_hash=content_hash)
        return vector


class TrackedMatchScorer:
    """`CandidateScorer` and `EvidenceChecker` for a Job Search run, through the match store.

    A posting already matched under the run's inputs -- the candidate's
    stored profile, their evidence now, this scorer -- is read back rather
    than scored again. Anything else is scored by the matcher and, when it is
    a catalog posting scored against the stored profile, stored. A run whose
    profile differs from the stored one (an inline query folded into its
    keywords) scores without the store: its matches are its own.
    """

    def __init__(self, matcher: PostingMatcher, store: SqlPostingMatchStore):
        """Bind the matcher and the store."""
        self.matcher = matcher
        self.store = store

    @property
    def version(self) -> str | None:
        """The matcher's version: what the recommendation ledger records a verdict under."""
        version = getattr(self.matcher, "version", None)
        return version if isinstance(version, str) else None

    @property
    def model_identity(self) -> tuple[str | None, str | None] | None:
        """`(provider, model)` behind the matcher's assessment, when it says."""
        identity = getattr(self.matcher, "model_identity", None)
        return identity if isinstance(identity, tuple) else None

    async def score(self, posting: NormalizedPosting, profile: SearchProfile) -> ScoredPosting:
        """The posting with its stored (or freshly scored) match."""
        tracked = self._tracked(posting, profile)
        if tracked is None:
            return await self.matcher.score(posting, profile)
        job_posting_id, inputs = tracked
        match = self.store.stored_match(
            profile.user_id, job_posting_id, inputs, posting.content_hash
        )
        if match is None or match.dedupe_key != posting.dedupe_key:
            match = await self.matcher.match(posting, profile)
            self.store.write(
                [
                    MatchOutcome(
                        user_id=profile.user_id,
                        job_posting_id=job_posting_id,
                        inputs=inputs,
                        content_hash=posting.content_hash,
                        match=match,
                    )
                ]
            )
        return ScoredPosting(
            posting=posting,
            score=match.score,
            components=match.components,
            reasons=match.reasons,
            match=match,
        )

    async def check(self, scored: ScoredPosting, profile: SearchProfile) -> EvidenceCheck:
        """The matcher's evidence check: it reads the match already attached."""
        return await self.matcher.check(scored, profile)

    def _tracked(
        self, posting: NormalizedPosting, profile: SearchProfile
    ) -> tuple[UUID, MatchInputs] | None:
        stored_profile = self.store.profile(profile.user_id)
        if stored_profile is None or stored_profile != profile:
            return None
        job_posting_id = self.store.posting_id(posting.posting_key)
        if job_posting_id is None:
            return None
        return job_posting_id, MatchInputs(
            profile_version=profile.profile_version,
            evidence_version=self.store.evidence_version(profile.user_id),
            scorer_version=self.matcher.version,
            extractor_version=posting.extractor_version,
        )


__all__ = [
    "CatalogEvidenceSimilarity",
    "CloudEmbedderRefused",
    "HardFilter",
    "MatchTracker",
    "PostingMatcher",
    "PostingReader",
    "RefreshReport",
    "TrackedMatchScorer",
]
