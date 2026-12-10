"""The job board registry over HTTP. Version 1.

- `GET /v1/boards` lists every registered board with its crawl state
  (`last_crawled_at`, `last_status`, `consecutive_failures`,
  `posting_count`). `?provider=` and `?enabled=true` narrow it.
- `POST /v1/boards` adds one. The token is checked against the provider's
  public API first (one read); an invalid token is a 422, an unreachable
  provider a 502, a board already registered a 409, and in each case nothing
  is stored. A Workday site needs `"acknowledge_terms": true`: that you have
  checked its `robots.txt` and terms.
- `POST /v1/boards/{id}/enable` and `/disable` turn a board on and off;
  enabling a Workday site that has no acknowledgement needs
  `{"acknowledge_terms": true}`.
- `DELETE /v1/boards/{id}` removes one.
- `POST /v1/boards/{id}/validate` asks the provider about a board again: the
  remedy for a degraded one. A board that answers has its failures cleared
  and is crawled afresh on its next turn; one the provider no longer has is
  marked `not_found`. An unreachable provider is a 502, and nothing changes.
- `GET /v1/boards/health` gives each enabled board's health and the crawl
  lag (`personalos.domain.board_health`). The integrations and failures
  views show the same, read through `get_board_health`.
- `GET /v1/boards/resolve?company=` returns candidate boards for a company,
  found by trying a few slugs against the four public APIs, for the caller to
  confirm with `POST /v1/boards`. It adds nothing.

**Scoped to the caller.** Boards are install-wide -- one per provider and
token -- and anyone authenticated may list them. A caller may enable,
disable or remove the boards it added; a token with `admin` may change any,
including those imported from the environment. Anyone else's board is a 404.
"""

from collections.abc import Callable
from datetime import datetime

from fastapi import APIRouter, Depends, Path, Query, Response
from pydantic import BaseModel, ConfigDict

from apps.api.auth import current_access, current_principal
from personalos.bootstrap import build_discovery_health, build_job_board_registry
from personalos.domain.auth import Principal, Scope
from personalos.domain.board_health import BoardHealth, DiscoveryHealth
from personalos.domain.job_boards import BoardCandidate, BoardProvider, JobBoard, JobBoardInput
from personalos.domain.ownership import ActorScope
from personalos.executor.job_boards import JobBoardRegistry
from personalos.persistence.database import SessionLocal

router = APIRouter()


class JobBoardsResponse(BaseModel):
    """Every board that matched."""

    boards: list[JobBoard]


class EnableBoardRequest(BaseModel):
    """Enabling a Workday site the first time needs the acknowledgement."""

    model_config = ConfigDict(extra="forbid")

    acknowledge_terms: bool = False


class BoardCandidatesResponse(BaseModel):
    """What resolution found, for the caller to confirm."""

    company: str
    candidates: list[BoardCandidate]


def get_job_board_registry() -> JobBoardRegistry:
    """FastAPI dependency: the registry over the configured database and public APIs."""
    return build_job_board_registry(SessionLocal)


class BoardHealthResponse(BaseModel):
    """Every enabled board's health, worst first, and how far behind the crawl is."""

    lag_seconds: float
    boards: list[BoardHealth]


def get_board_health() -> Callable[[], DiscoveryHealth]:
    """FastAPI dependency: reads board health now, as the board gauges do."""
    read = build_discovery_health(SessionLocal)
    return lambda: read(datetime.utcnow())


def boards_by_health(health: DiscoveryHealth) -> list[BoardHealth]:
    """Unhealthy boards first (worst first), then the healthy ones by id."""
    unhealthy = health.unhealthy()
    return unhealthy + sorted(
        (board for board in health.boards if board.healthy), key=lambda board: board.board_id
    )


def _manages_every_board(principal: Principal) -> bool:
    return principal.has(Scope.ADMIN)


@router.get("/boards", response_model=JobBoardsResponse)
def list_boards(
    provider: BoardProvider | None = Query(default=None),
    enabled: bool | None = Query(default=None, description="true: only enabled boards"),
    registry: JobBoardRegistry = Depends(get_job_board_registry),
):
    """Every registered board, with when it was last read and how that went."""
    boards = registry.boards(provider=provider, enabled_only=bool(enabled))
    if enabled is False:
        boards = [board for board in boards if not board.enabled]
    return JobBoardsResponse(boards=boards)


@router.get("/boards/health", response_model=BoardHealthResponse)
def board_health(read: Callable[[], DiscoveryHealth] = Depends(get_board_health)):
    """Each enabled board's health, unhealthy ones first, and the crawl lag."""
    health = read()
    return BoardHealthResponse(lag_seconds=health.lag_seconds, boards=boards_by_health(health))


@router.get("/boards/resolve", response_model=BoardCandidatesResponse)
async def resolve_boards(
    company: str = Query(min_length=1, max_length=200),
    registry: JobBoardRegistry = Depends(get_job_board_registry),
):
    """Candidate boards for a company, from the four public APIs. Adds nothing."""
    return BoardCandidatesResponse(company=company, candidates=await registry.resolve(company))


@router.post("/boards", response_model=JobBoard, status_code=201)
async def add_board(
    board: JobBoardInput,
    http_response: Response,
    registry: JobBoardRegistry = Depends(get_job_board_registry),
    access: ActorScope = Depends(current_access),
):
    """Validate a board against its provider and register it."""
    added = await registry.add(board, access=access)
    http_response.headers["Location"] = f"/v1/boards/{added.id}"
    return added


@router.post("/boards/{board_id}/enable", response_model=JobBoard)
def enable_board(
    body: EnableBoardRequest | None = None,
    board_id: int = Path(ge=1),
    registry: JobBoardRegistry = Depends(get_job_board_registry),
    principal: Principal = Depends(current_principal),
    access: ActorScope = Depends(current_access),
):
    """Turn a board on."""
    return registry.enable(
        board_id,
        access=access,
        include_unowned=_manages_every_board(principal),
        acknowledge_terms=bool(body and body.acknowledge_terms),
    )


@router.post("/boards/{board_id}/disable", response_model=JobBoard)
def disable_board(
    board_id: int = Path(ge=1),
    registry: JobBoardRegistry = Depends(get_job_board_registry),
    principal: Principal = Depends(current_principal),
    access: ActorScope = Depends(current_access),
):
    """Turn a board off. It stays registered, with its history."""
    return registry.disable(
        board_id, access=access, include_unowned=_manages_every_board(principal)
    )


@router.post("/boards/{board_id}/validate", response_model=JobBoard)
async def validate_board(
    board_id: int = Path(ge=1),
    registry: JobBoardRegistry = Depends(get_job_board_registry),
    principal: Principal = Depends(current_principal),
    access: ActorScope = Depends(current_access),
):
    """Ask the provider about a board again, and record what it said."""
    return await registry.revalidate(
        board_id, access=access, include_unowned=_manages_every_board(principal)
    )


@router.delete("/boards/{board_id}", response_model=JobBoard)
def remove_board(
    board_id: int = Path(ge=1),
    registry: JobBoardRegistry = Depends(get_job_board_registry),
    principal: Principal = Depends(current_principal),
    access: ActorScope = Depends(current_access),
):
    """Remove a board. Returns what was removed."""
    return registry.remove(board_id, access=access, include_unowned=_manages_every_board(principal))


__all__ = ["boards_by_health", "get_board_health", "get_job_board_registry", "router"]
