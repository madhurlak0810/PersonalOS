"""Tracked alignment: a posting's match against a candidate, kept over time.

A Job Search run scores postings into its own state and forgets them. This
module is the shape of the matches that outlive a run: one per posting,
candidate and set of inputs, written by the match consumer as postings are
discovered and change (`apps.worker.event_routing.PostingMatchHandler`), and
read back by `GET /v1/postings/matches`, the daily `postings.matched` digest,
and the next Job Search run.

**What a match is keyed by.** `MatchInputs`: the candidate's profile version,
the version of their evidence, and the scorer's version. A change to any of
them is a new match, not an overwrite of the old one. The posting's content
(`content_hash`) and the requirement extractor are checked as well: a change
to either re-scores the match of the same inputs in place. Nothing else
re-scores: an unchanged posting delivered again is left alone.

**The digest is a read.** `postings.matched` lists APPLY and MAYBE matches no
digest has listed before. It is an event in the outbox, not a message to
anyone, so it needs no approval; an email digest would be an outward write
and would.
"""

import hashlib
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from personalos.domain.job_search import (
    AlignedProject,
    MatchedRequirement,
    MissingRequirement,
    Recommendation,
    SimilarEvidence,
)
from personalos.domain.models import EvidenceSourceType

#: Event type of the daily digest of new APPLY and MAYBE matches.
POSTINGS_MATCHED_EVENT = "postings.matched"

#: `EventEnvelope.source` of the events tracked alignment stages.
MATCH_EVENT_SOURCE = "posting_matches"

#: Recommendations the digest lists.
DIGEST_RECOMMENDATIONS: tuple[Recommendation, ...] = (Recommendation.APPLY, Recommendation.MAYBE)

#: `evidence_version` of a candidate with no evidence on file.
NO_EVIDENCE_VERSION = "none"

#: Page size when the caller names none, and the most one page may hold.
DEFAULT_MATCH_PAGE_SIZE = 50
MAX_MATCH_PAGE_SIZE = 200

#: Characters of a cited chunk's text the listing shows.
EVIDENCE_EXCERPT_CHARS = 280


def evidence_version(chunks: Iterable[tuple[str, str, str]]) -> str:
    """The version of a candidate's evidence: a digest of what is on file.

    `chunks` are `(evidence_id, embedding_model, embedding_version)` of every
    active chunk. A chunk's id is derived from its text at ingestion, so new,
    edited or dropped resume text -- or a re-embedding -- changes the digest,
    and a re-ingest of the same file does not. Order does not matter.
    """
    entries = sorted(f"{chunk_id}:{model}@{version}" for chunk_id, model, version in chunks)
    if not entries:
        return NO_EVIDENCE_VERSION
    return hashlib.sha256("\n".join(entries).encode("utf-8")).hexdigest()[:32]


@dataclass(frozen=True)
class MatchInputs:
    """What a match is computed from, besides the posting itself.

    The first three are the key of a stored match. `extractor_version` is
    the requirement extractor the posting was read with; like the posting's
    content, a change to it re-scores the match of the same key.
    """

    profile_version: int
    evidence_version: str
    scorer_version: str
    extractor_version: str | None = None


class MatchState(str, Enum):
    """Whether a match's posting is still listed."""

    OPEN = "open"
    CLOSED = "closed"


class PostingMatchQuery(BaseModel):
    """Which of the candidate's current matches to list, a page at a time."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    recommendations: tuple[Recommendation, ...] = ()
    board: str | None = None
    company: str | None = None
    #: Only matches scored at or after this time.
    since: datetime | None = None
    state: MatchState | None = None
    limit: int = Field(default=DEFAULT_MATCH_PAGE_SIZE, ge=1, le=MAX_MATCH_PAGE_SIZE)
    offset: int = Field(default=0, ge=0)


class CitedEvidence(BaseModel):
    """One evidence chunk a match cites, as the candidate's own listing shows it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    evidence_id: str
    source_type: EvidenceSourceType
    source_ref: str | None = None
    excerpt: str
    #: True when the chunk was retired since the match was scored: the
    #: citation still resolves, but it is no longer evidence.
    retired: bool = False


class PostingMatch(BaseModel):
    """One current match: the posting, its verdict, and what it rests on."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    match_id: UUID
    job_posting_id: UUID
    title: str
    company: str
    source: str
    board: str | None = None
    location: str | None = None
    url: str | None = None
    score: float
    recommendation: Recommendation
    components: dict[str, float]
    weights: dict[str, float]
    #: Covered requirements, each citing the evidence chunk that meets it.
    matched_requirements: tuple[MatchedRequirement, ...] = ()
    missing_requirements: tuple[MissingRequirement, ...] = ()
    #: The chunks the similarity component came from, when it is a component.
    similarity_evidence: tuple[SimilarEvidence, ...] = ()
    #: The candidate's projects that cover stated requirements, and which.
    aligned_projects: tuple[AlignedProject, ...] = ()
    risks: tuple[str, ...] = ()
    reasons: tuple[str, ...] = ()
    #: Every chunk cited above, once each.
    evidence: tuple[CitedEvidence, ...] = ()
    state: MatchState
    profile_version: int
    evidence_version: str
    scorer_version: str
    content_version: int
    scored_at: datetime
    closed_at: datetime | None = None


class PostingMatchPage(BaseModel):
    """One page of the candidate's current matches, best first."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    matches: list[PostingMatch]
    total: int
    limit: int
    offset: int
    #: Pass as `offset` for the next page; absent on the last one.
    next_offset: int | None = None


class DigestEntry(BaseModel):
    """One match a `postings.matched` digest lists. A pointer and a verdict, no evidence."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    match_id: UUID
    job_posting_id: UUID
    title: str
    company: str
    recommendation: Recommendation
    score: float
    scored_at: datetime


__all__ = [
    "CitedEvidence",
    "DEFAULT_MATCH_PAGE_SIZE",
    "DIGEST_RECOMMENDATIONS",
    "DigestEntry",
    "EVIDENCE_EXCERPT_CHARS",
    "MATCH_EVENT_SOURCE",
    "MAX_MATCH_PAGE_SIZE",
    "MatchInputs",
    "MatchState",
    "NO_EVIDENCE_VERSION",
    "POSTINGS_MATCHED_EVENT",
    "PostingMatch",
    "PostingMatchPage",
    "PostingMatchQuery",
    "evidence_version",
]
