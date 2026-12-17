"""The caller's recommendation ledger over HTTP. Version 1.

- `GET /v1/outcomes/summary`: counts and rates -- response and interview
  rate by recommendation band, kind, board, score band and score component,
  and the median days to a first response -- each beside its sample size.
  Below the minimum sample size (`?min_sample=`, OUTCOME_MIN_SAMPLE_SIZE by
  default) a rate has no value and says "not enough data".
- `GET /v1/outcomes/recommendations`: the caller's latest recommendations,
  newest first, each with its decisions and outcomes.
- `GET /v1/outcomes/recommendations/{id}`: one recommendation's timeline.
- `POST /v1/outcomes/recommendations/{id}/decision`: accept or reject it.
- `POST /v1/outcomes/recommendations/{id}/outcomes`: record something that
  happened off-system (a phone screen, a referral's answer).
- `POST /v1/outcomes/recommendations/{id}/corrections`: correct it. A new
  recommendation that supersedes it; the old one is not changed.

Filters on the two listings: `since` and `until` (made at or after, before),
`kind` and `band` (may be repeated), `board` (a board token or a provider),
`company` and `score_band` (`0.6-0.8`, may be repeated).

**The ledger is the caller's own.** The store filters by the caller's
`ActorScope` in its own query; another actor's recommendation is a 404, as if
it did not exist. Nothing here changes scoring: the summary's `hints` are
suggestions for a new scorer version, which goes through the eval harness.
"""

from datetime import datetime
from uuid import UUID

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel, ConfigDict, Field

from apps.api.auth import current_access, current_actor
from personalos.bootstrap import build_recommendation_ledger
from personalos.domain.errors import NotFound
from personalos.domain.job_search import Recommendation
from personalos.domain.ownership import ActorScope
from personalos.domain.recommendations import (
    DEFAULT_TIMELINE_PAGE_SIZE,
    MAX_NOTE_CHARS,
    MAX_REASONING_CHARS,
    MAX_TIMELINE_PAGE_SIZE,
    DecisionKind,
    OutcomeKind,
    OutcomeQuery,
    OutcomeSummary,
    RecommendationKind,
    RecommendationTimeline,
    TimelinePage,
)
from personalos.persistence.database import SessionLocal
from personalos.persistence.recommendations import SqlRecommendationLedger

router = APIRouter()


def get_recommendation_ledger() -> SqlRecommendationLedger:
    """FastAPI dependency: the ledger over the configured database."""
    return build_recommendation_ledger(SessionLocal)


def _query(
    since: datetime | None = Query(default=None, description="Made at or after this time."),
    until: datetime | None = Query(default=None, description="Made before this time."),
    kind: list[RecommendationKind] | None = Query(default=None),
    band: list[Recommendation] | None = Query(default=None),
    board: str | None = Query(default=None, max_length=255, description="Board token or provider."),
    company: str | None = Query(default=None, max_length=255),
    score_band: list[str] | None = Query(default=None, description="As `0.6-0.8`."),
    limit: int = Query(default=DEFAULT_TIMELINE_PAGE_SIZE, ge=1, le=MAX_TIMELINE_PAGE_SIZE),
    offset: int = Query(default=0, ge=0),
) -> OutcomeQuery:
    return OutcomeQuery(
        since=since,
        until=until,
        kinds=tuple(kind or ()),
        bands=tuple(band or ()),
        board=board or None,
        company=company or None,
        score_bands=tuple(item for item in (score_band or ()) if item),
        limit=limit,
        offset=offset,
    )


@router.get("/outcomes/summary", response_model=OutcomeSummary)
def outcome_summary(
    query: OutcomeQuery = Depends(_query),
    min_sample: int | None = Query(default=None, ge=1, le=10_000),
    ledger: SqlRecommendationLedger = Depends(get_recommendation_ledger),
    access: ActorScope = Depends(current_access),
):
    """Response and interview rates by band, kind, board, score band and component, with counts."""
    return ledger.summary(query, access=access, min_sample_size=min_sample)


@router.get("/outcomes/recommendations", response_model=TimelinePage)
def list_recommendations(
    query: OutcomeQuery = Depends(_query),
    ledger: SqlRecommendationLedger = Depends(get_recommendation_ledger),
    access: ActorScope = Depends(current_access),
):
    """The caller's latest recommendations, newest first, with their decisions and outcomes."""
    return ledger.page(query, access=access)


@router.get("/outcomes/recommendations/{recommendation_id}", response_model=RecommendationTimeline)
def get_recommendation(
    recommendation_id: UUID,
    ledger: SqlRecommendationLedger = Depends(get_recommendation_ledger),
    access: ActorScope = Depends(current_access),
):
    """One recommendation: what it said, what was decided, what happened."""
    timeline = ledger.timeline(recommendation_id, access=access)
    if timeline is None:
        raise NotFound(
            f"recommendation '{recommendation_id}' not found",
            details={"recommendation_id": str(recommendation_id)},
        )
    return timeline


class DecisionRequest(BaseModel):
    """Accept or reject a recommendation. Ignored and expired are the system's to record."""

    model_config = ConfigDict(extra="forbid")

    decision: DecisionKind
    note: str | None = Field(default=None, max_length=MAX_NOTE_CHARS)


@router.post(
    "/outcomes/recommendations/{recommendation_id}/decision",
    response_model=RecommendationTimeline,
)
def decide_recommendation(
    recommendation_id: UUID,
    body: DecisionRequest,
    ledger: SqlRecommendationLedger = Depends(get_recommendation_ledger),
    access: ActorScope = Depends(current_access),
    actor: str = Depends(current_actor),
):
    """Record that the caller accepted or rejected a recommendation. Accepting is not completing."""
    return ledger.decide(
        recommendation_id, body.decision, access=access, actor=actor, note=body.note
    )


class OutcomeRequest(BaseModel):
    """Something that happened off-system."""

    model_config = ConfigDict(extra="forbid")

    outcome: OutcomeKind
    occurred_at: datetime | None = Field(default=None, description="Now when omitted.")
    note: str | None = Field(default=None, max_length=MAX_NOTE_CHARS)


@router.post(
    "/outcomes/recommendations/{recommendation_id}/outcomes",
    response_model=RecommendationTimeline,
)
def record_outcome(
    recommendation_id: UUID,
    body: OutcomeRequest,
    ledger: SqlRecommendationLedger = Depends(get_recommendation_ledger),
    access: ActorScope = Depends(current_access),
    actor: str = Depends(current_actor),
):
    """Record an outcome by hand: a phone screen, a referral's answer."""
    return ledger.record_outcome(
        recommendation_id,
        body.outcome,
        access=access,
        actor=actor,
        occurred_at=body.occurred_at,
        note=body.note,
    )


class CorrectionRequest(BaseModel):
    """What was wrong with a recommendation. What is left out is carried over."""

    model_config = ConfigDict(extra="forbid")

    note: str = Field(min_length=1, max_length=MAX_NOTE_CHARS)
    kind: RecommendationKind | None = None
    band: Recommendation | None = None
    reasoning_summary: str | None = Field(default=None, max_length=MAX_REASONING_CHARS)


@router.post(
    "/outcomes/recommendations/{recommendation_id}/corrections",
    response_model=RecommendationTimeline,
)
def correct_recommendation(
    recommendation_id: UUID,
    body: CorrectionRequest,
    ledger: SqlRecommendationLedger = Depends(get_recommendation_ledger),
    access: ActorScope = Depends(current_access),
    actor: str = Depends(current_actor),
):
    """Correct a recommendation: a new row that supersedes it. Returns the new one."""
    return ledger.correct(
        recommendation_id,
        access=access,
        actor=actor,
        note=body.note,
        kind=body.kind,
        band=body.band,
        reasoning_summary=body.reasoning_summary,
    )


__all__ = ["router", "get_recommendation_ledger"]
