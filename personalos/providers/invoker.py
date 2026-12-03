"""Tool-boundary adapter for job providers.

Bridges the `ToolInvoker` port to the registered `JobProvider`s, so a provider
call is reachable only as an `ApprovedIntent` -- which is what makes its
`READ_EXTERNAL` classification a decision the policy engine recorded rather
than a comment.
"""

from collections.abc import Iterable
from typing import Any

from personalos.domain.discovery import BoardLister
from personalos.domain.errors import ErrorCode, PersonalOSError
from personalos.domain.job_boards import JobBoard
from personalos.domain.job_search import SearchProfile
from personalos.policy import ApprovedIntent, PolicyViolation
from personalos.providers.base import JobProvider

#: Server name provider calls are addressed to, as in `job_providers.search`.
JOB_PROVIDERS_SERVER = "job_providers"
SEARCH_TOOL = "search"
GET_JOB_TOOL = "get_job"
HEALTH_CHECK_TOOL = "health_check"
#: One registered board, read whole for the background crawl. Addressed to
#: the board's provider like the others; served by the invoker's `lister`.
CRAWL_BOARD_TOOL = "crawl_board"


class JobProviderInvoker:
    """Executes approved `job_providers.*` intents against named providers."""

    def __init__(self, providers: Iterable[JobProvider], *, lister: BoardLister | None = None):
        """Register providers by their `name`, and the lister `crawl_board` reads through."""
        self.providers: dict[str, JobProvider] = {}
        for provider in providers:
            if provider.name in self.providers:
                raise ValueError(f"duplicate job provider name '{provider.name}'")
            self.providers[provider.name] = provider
        self.lister = lister

    async def invoke(self, approved: ApprovedIntent) -> dict[str, Any]:
        """Run one read against one provider, returning an adapter payload."""
        if not isinstance(approved, ApprovedIntent):
            raise PolicyViolation(
                f"JobProviderInvoker requires an ApprovedIntent, got {type(approved).__name__}"
            )
        if approved.intent.mutating:
            raise PolicyViolation(
                f"job providers are read-only; refusing mutating intent '{approved.intent.tool_ref}'"
            )

        arguments = approved.arguments
        if approved.tool == CRAWL_BOARD_TOOL:
            return await self._crawl_board(arguments)
        provider = self.providers.get(str(arguments.get("provider")))
        if provider is None:
            return _failure(
                f"unknown job provider '{arguments.get('provider')}'", ErrorCode.NOT_FOUND
            )

        try:
            return await self._read(provider, approved.tool, arguments)
        except PersonalOSError as exc:
            return _failure(exc.message, exc.code)
        except Exception as exc:  # noqa: BLE001 - a provider bug is a tool failure, not a crash
            return _failure(f"{type(exc).__name__}: {exc}", ErrorCode.TOOL_FAILURE)

    @staticmethod
    async def _read(provider: JobProvider, tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Run `tool` against `provider`; errors are the caller's to map."""
        if tool == SEARCH_TOOL:
            profile = SearchProfile.model_validate(arguments.get("profile"))
            found = await provider.search(profile)
            postings = [raw.model_dump(mode="json") for raw in found]
        elif tool == GET_JOB_TOOL:
            raw = await provider.get_job(str(arguments.get("source_job_id")))
            postings = [raw.model_dump(mode="json")] if raw else []
        elif tool == HEALTH_CHECK_TOOL:
            check = getattr(provider, "health_check", None)
            if check is not None:
                await check()
            return {"success": True, "result": {"healthy": True}, "error": None}
        else:
            return _failure(f"unknown job provider tool '{tool}'", ErrorCode.NOT_FOUND)
        return {"success": True, "result": {"postings": postings}, "error": None}

    async def _crawl_board(self, arguments: dict[str, Any]) -> dict[str, Any]:
        """List one board whole: its status, its total, and every posting."""
        if self.lister is None:
            return _failure("no board lister is wired for crawl_board", ErrorCode.NOT_FOUND)
        try:
            board = JobBoard.model_validate(arguments.get("board"))
            if board.provider.value != arguments.get("provider"):
                return _failure("crawl_board names two different providers", ErrorCode.VALIDATION)
            queries = [str(query) for query in arguments.get("queries") or ()]
            listing = await self.lister.list_board(board, queries=queries)
        except PersonalOSError as exc:
            return _failure(exc.message, exc.code)
        except Exception as exc:  # noqa: BLE001 - a provider bug is a tool failure, not a crash
            return _failure(f"{type(exc).__name__}: {exc}", ErrorCode.TOOL_FAILURE)
        return {
            "success": True,
            "result": {
                "status": listing.status.value,
                "posting_count": listing.posting_count,
                "postings": [raw.model_dump(mode="json") for raw in listing.postings],
            },
            "error": None,
        }


def _failure(error: str, code: ErrorCode) -> dict[str, Any]:
    return {"success": False, "result": None, "error": error, "error_code": code.value}


__all__ = [
    "JobProviderInvoker",
    "JOB_PROVIDERS_SERVER",
    "SEARCH_TOOL",
    "GET_JOB_TOOL",
    "HEALTH_CHECK_TOOL",
    "CRAWL_BOARD_TOOL",
]
