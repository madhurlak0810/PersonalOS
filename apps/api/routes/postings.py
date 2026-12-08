"""The caller's tracked matches over HTTP. Version 1.

- `GET /v1/postings/matches` lists the caller's current matches, best first:
  each posting with its score, recommendation and components, the covered
  requirements and the evidence chunk each cites, the missing requirements,
  and the chunks behind the similarity component. `?recommendation=` (may be
  repeated), `?board=`, `?company=`, `?since=` (scored at or after) and
  `?state=open|closed` narrow it; `limit` and `offset` page it.

Matches are written by the worker as postings are discovered and change
(`apps.worker.event_routing.PostingMatchHandler`), not by this route: it only
reads.

**The listing is the caller's own.** The store filters by the caller's
`ActorScope` in its own query; there is no `user_id` to ask for anyone
else's, and the evidence a match cites is looked up among its owner's chunks
only.
"""

from datetime import datetime

from fastapi import APIRouter, Depends, Query

from apps.api.auth import current_access
from personalos.bootstrap import build_posting_match_store
from personalos.domain.job_search import Recommendation
from personalos.domain.ownership import ActorScope
from personalos.domain.posting_matches import (
    DEFAULT_MATCH_PAGE_SIZE,
    MAX_MATCH_PAGE_SIZE,
    MatchState,
    PostingMatchPage,
    PostingMatchQuery,
)
from personalos.persistence.database import SessionLocal
from personalos.persistence.posting_matches import SqlPostingMatchStore

router = APIRouter()


def get_posting_match_store() -> SqlPostingMatchStore:
    """FastAPI dependency: the match store over the configured database."""
    return build_posting_match_store(SessionLocal)


@router.get("/postings/matches", response_model=PostingMatchPage)
def list_posting_matches(
    recommendation: list[Recommendation] | None = Query(default=None),
    board: str | None = Query(default=None, max_length=255),
    company: str | None = Query(default=None, max_length=255),
    since: datetime | None = Query(default=None, description="Scored at or after this time."),
    state: MatchState | None = Query(default=None),
    limit: int = Query(default=DEFAULT_MATCH_PAGE_SIZE, ge=1, le=MAX_MATCH_PAGE_SIZE),
    offset: int = Query(default=0, ge=0),
    store: SqlPostingMatchStore = Depends(get_posting_match_store),
    access: ActorScope = Depends(current_access),
):
    """The caller's current matches, with the evidence each cites and what each is missing."""
    return store.page(
        PostingMatchQuery(
            recommendations=tuple(recommendation or ()),
            board=board or None,
            company=company or None,
            since=since,
            state=state,
            limit=limit,
            offset=offset,
        ),
        access=access,
    )


__all__ = ["router", "get_posting_match_store"]
