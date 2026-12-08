"""Reading one board for the background crawl.

`ProviderBoardLister` is the `BoardLister` behind the worker's crawl loop
(`apps.worker.discovery`), reached only through the tool gateway as
`job_providers.crawl_board` (`personalos.executor.job_discovery`). Unlike an
adapter's `search`, it reads *any* registered board -- the registry may gain
one while the worker runs -- and returns its postings unfiltered, since one
crawl serves every candidate.

Everything polite about the live adapters still holds, because it goes
through the same `ProviderHttp`: the per-provider pacing (0.5 s, 1 s for
Workday), `Retry-After`, jittered retries and the generic User-Agent. The
difference is that the pacing is per *host* and shared, through a
`HostPacer`: forty Greenhouse boards are forty requests to one host, spaced
as one stream however many crawls and workers run at once.
"""

from collections.abc import Mapping, Sequence

import httpx

from personalos.domain.discovery import BoardListing, HostPacer, KnownPostings
from personalos.domain.job_boards import BoardProvider, JobBoard
from personalos.providers import ashby, greenhouse, lever, workday
from personalos.providers.http import (
    DEFAULT_MIN_INTERVAL_SECONDS,
    DEFAULT_TIMEOUT_SECONDS,
    ProviderHttp,
)

#: Each provider's spacing between requests to one host, as its adapter uses.
DEFAULT_INTERVALS: Mapping[BoardProvider, float] = {
    BoardProvider.GREENHOUSE: DEFAULT_MIN_INTERVAL_SECONDS,
    BoardProvider.LEVER: DEFAULT_MIN_INTERVAL_SECONDS,
    BoardProvider.ASHBY: DEFAULT_MIN_INTERVAL_SECONDS,
    BoardProvider.WORKDAY: workday.DEFAULT_MIN_INTERVAL_SECONDS,
}


class ProviderBoardLister:
    """Lists one board of any provider, paced per host through `pacer`."""

    def __init__(
        self,
        pacer: HostPacer | None = None,
        *,
        client: httpx.AsyncClient | None = None,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        intervals: Mapping[BoardProvider, float] | None = None,
        workday_max_pages: int = workday.DEFAULT_MAX_PAGES,
        workday_max_details: int = workday.DEFAULT_MAX_DETAILS,
        http: Mapping[BoardProvider, ProviderHttp] | None = None,
    ):
        """Build one HTTP layer per provider, each paced at that provider's interval.

        `intervals` replaces the default spacing per provider (a test makes
        it short; it cannot make a host faster than a pacer's configured
        floor). `http` replaces the HTTP layer outright, for tests.
        """
        spacing = {**DEFAULT_INTERVALS, **(intervals or {})}
        self.http: dict[BoardProvider, ProviderHttp] = dict(http or {})
        for provider in BoardProvider:
            self.http.setdefault(
                provider,
                ProviderHttp(
                    provider.value,
                    client=client,
                    timeout=timeout,
                    min_interval=spacing[provider],
                    pacer=pacer,
                ),
            )
        self.workday_max_pages = workday_max_pages
        self.workday_max_details = workday_max_details

    async def list_board(
        self,
        board: JobBoard,
        *,
        queries: Sequence[str] = (),
        known: KnownPostings | None = None,
    ) -> BoardListing:
        """Every posting `board` lists. Raises `ProviderUnavailable` if it could not be read.

        Given the board's seen-set (`known`), incrementally: conditional on
        the board's validators, and fetching or returning only the postings
        that are new or changed (see each adapter's `list_board`).
        """
        provider = BoardProvider(board.provider)
        http = self.http[provider]
        if provider is BoardProvider.GREENHOUSE:
            return await greenhouse.list_board(http, board.token, board.company, known=known)
        if provider is BoardProvider.LEVER:
            return await lever.list_board(http, board.token, board.company, known=known)
        if provider is BoardProvider.ASHBY:
            return await ashby.list_board(http, board.token, board.company, known=known)
        return await workday.list_site(
            http,
            board.token,
            board.company,
            queries=queries,
            max_pages=self.workday_max_pages,
            max_details=self.workday_max_details,
            known=known,
        )


__all__ = ["DEFAULT_INTERVALS", "ProviderBoardLister"]
