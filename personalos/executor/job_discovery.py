"""Job discovery through the tool boundary.

`GatewayJobProvider` is what the Job Search graph is actually handed as a
provider. It holds no HTTP client and no adapter -- only a `ToolGateway` --
so every search and every `get_job` is a `ToolIntent` the policy engine
classifies (`READ_EXTERNAL`), records, and can refuse.

`GatewayBoardLister` is the same for the worker's background crawl
(`apps.worker.discovery`): one `job_providers.crawl_board` intent per board
per crawl.
"""

from collections.abc import Sequence
from typing import Any

from personalos.domain.context import ExecutionContext
from personalos.domain.discovery import BoardListing, KnownPostings
from personalos.domain.health import HealthCheckResult, run_check
from personalos.domain.job_boards import JobBoard
from personalos.domain.job_search import RawPosting, SearchProfile
from personalos.executor.retry import dispatch_with_retry
from personalos.policy import IntentOrigin, ToolIntent
from personalos.tools.gateway import ToolGateway

#: Mirrors `personalos.providers.invoker`; the executor layer may not import an
#: adapter package, so the address is restated here as the policy tables do.
JOB_PROVIDERS_SERVER = "job_providers"
SEARCH_TOOL = "search"
GET_JOB_TOOL = "get_job"
HEALTH_CHECK_TOOL = "health_check"
CRAWL_BOARD_TOOL = "crawl_board"


class GatewayJobProvider:
    """A `JobProvider` whose calls are dispatched as policy-checked intents."""

    def __init__(
        self,
        name: str,
        gateway: ToolGateway,
        *,
        context: ExecutionContext | None = None,
    ):
        """Bind one provider name to the gateway that can reach it."""
        if gateway is None:
            raise ValueError("GatewayJobProvider requires a ToolGateway")
        self.name = name
        self.gateway = gateway
        self.context = context

    @property
    def integration(self) -> str:
        """The integration `health_check` reports on: the provider's own name."""
        return self.name

    async def health_check(self) -> HealthCheckResult:
        """Ask the provider for its cheapest read, once, without retrying.

        Through the gateway like every other call, so the probe is a recorded
        `READ_EXTERNAL` decision too. Not retried: a probe is asked again on
        the next scheduled check, and a backoff here would only delay the sweep.
        """

        async def probe() -> None:
            intent = ToolIntent(
                server=JOB_PROVIDERS_SERVER,
                tool=HEALTH_CHECK_TOOL,
                arguments={"provider": self.name},
                origin=IntentOrigin.SYSTEM,
                mutating=False,
                requested_by=f"executor:job_discovery#{HEALTH_CHECK_TOOL}",
                **({"context": self.context} if self.context else {}),
            )
            (await self.gateway.dispatch(intent)).unwrap()

        return await run_check(self.integration, probe)

    async def search(self, profile: SearchProfile) -> Sequence[RawPosting]:
        """Search the provider for postings matching the profile."""
        return await self._read(
            SEARCH_TOOL, {"provider": self.name, "profile": profile.model_dump(mode="json")}
        )

    async def get_job(self, source_job_id: str) -> RawPosting | None:
        """Fetch one posting by the provider's own id."""
        postings = await self._read(
            GET_JOB_TOOL, {"provider": self.name, "source_job_id": source_job_id}
        )
        return postings[0] if postings else None

    async def _read(self, tool: str, arguments: dict[str, Any]) -> list[RawPosting]:
        """Dispatch one read. Never mutating, and `SYSTEM` origin: the intent's
        shape is fixed here, and nothing a posting says can reach it."""
        intent = ToolIntent(
            server=JOB_PROVIDERS_SERVER,
            tool=tool,
            arguments=arguments,
            origin=IntentOrigin.SYSTEM,
            mutating=False,
            requested_by=f"executor:job_discovery#{tool}",
            **({"context": self.context} if self.context else {}),
        )
        result = await dispatch_with_retry(self.gateway, intent)
        return [RawPosting.model_validate(raw) for raw in result.unwrap().get("postings", [])]


class GatewayBoardLister:
    """A `BoardLister` whose every read is a policy-checked `crawl_board` intent.

    Dispatched once, not retried: the HTTP layer underneath already retries
    with backoff, and a crawl that still fails is a failed crawl -- the board
    backs off and the next sweep tries again, which is the retry that matters.
    """

    def __init__(self, gateway: ToolGateway, *, context: ExecutionContext | None = None):
        """Take the gateway the crawl's reads go through."""
        if gateway is None:
            raise ValueError("GatewayBoardLister requires a ToolGateway")
        self.gateway = gateway
        self.context = context

    async def list_board(
        self,
        board: JobBoard,
        *,
        queries: Sequence[str] = (),
        known: KnownPostings | None = None,
    ) -> BoardListing:
        """Read `board`, incrementally against `known` when given.

        Raises the mapped tool failure when it could not be read.
        """
        arguments: dict[str, Any] = {
            "provider": board.provider.value,
            "board": board.model_dump(mode="json"),
            "queries": list(queries),
        }
        if known is not None:
            arguments["known"] = known.to_json()
        intent = ToolIntent(
            server=JOB_PROVIDERS_SERVER,
            tool=CRAWL_BOARD_TOOL,
            arguments=arguments,
            origin=IntentOrigin.SYSTEM,
            mutating=False,
            requested_by=f"executor:job_discovery#{CRAWL_BOARD_TOOL}",
            **({"context": self.context} if self.context else {}),
        )
        result = (await self.gateway.dispatch(intent)).unwrap()
        return BoardListing.from_json(result)


__all__ = ["GatewayBoardLister", "GatewayJobProvider"]
