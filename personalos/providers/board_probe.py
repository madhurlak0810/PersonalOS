"""Is this a board? One read of a provider's public API, and slug resolution built on it.

`PublicBoardProbe` binds the `personalos.domain.job_boards.BoardProbe` port.
It is how the registry checks a token before storing it, and how a company
name becomes candidate boards for a person to confirm. Every read goes
through `ProviderHttp` like the adapters' own (generic User-Agent, no
credential, paced per provider, GET or a read-only query POST), but with a
single attempt: a probe answers now or says the board could not be reached.

What each provider is asked -- the cheapest documented read that only a real
board answers:

| Provider | Read | A board is |
| --- | --- | --- |
| Greenhouse | `GET boards-api.greenhouse.io/v1/boards/<token>` | a 200 with the board's `name` |
| Lever | `GET api.lever.co/v0/postings/<site>?mode=json&limit=1` | a 200 with a JSON list |
| Ashby | `GET api.ashbyhq.com/posting-api/job-board/<board>` | a 200 with a `jobs` list |
| Workday | `POST <host>/wday/cxs/<tenant>/<site>/jobs`, one result | a 200 with `total`/`jobPostings` |

A 4xx (404 above all) means "no such board"; a timeout, a 5xx, a body that is
not JSON or a refused connection means the provider could not be asked, which
is `BoardUnreachable` and is never mistaken for an answer.

**Resolution is bounded, and it never crawls.** `resolve` takes the few slugs
`candidate_slugs` proposes and tries each on Greenhouse, Lever and Ashby, and
on Workday tries the first slug as a tenant on a short fixed list of data
centres and site names. That is at most `MAX_CANDIDATE_SLUGS * 3 +
len(WORKDAY_DATA_CENTERS) * len(WORKDAY_SITE_NAMES)` reads against the same
endpoints the adapters use. It never fetches a career page, follows a link or
asks a search engine; what it finds is only a candidate until a person adds
it, and a Workday candidate still needs their terms acknowledgement.
"""

import asyncio
import logging
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any

import httpx

from personalos.domain.errors import ValidationFailed
from personalos.domain.job_boards import (
    BoardCandidate,
    BoardProbeResult,
    BoardProvider,
    BoardUnreachable,
    board_url,
    candidate_slugs,
    normalize_token,
    requires_terms_acknowledgement,
)
from personalos.domain.retry_policy import READ
from personalos.providers import ashby, greenhouse, lever
from personalos.providers.base import ProviderUnavailable
from personalos.providers.http import ProviderHttp
from personalos.providers.text import items, mapping, number, text
from personalos.providers.workday import WorkdaySite

logger = logging.getLogger(__name__)

#: Workday data centres tried for a candidate tenant, most common first.
WORKDAY_DATA_CENTERS: tuple[int, ...] = (1, 5, 3)
#: Career-site names tried for a candidate tenant, most common first.
WORKDAY_SITE_NAMES: tuple[str, ...] = ("External", "Careers")
#: A probe is answered quickly or treated as unreachable.
PROBE_TIMEOUT_SECONDS = 10.0
#: One attempt: a probe that needs retrying has its answer.
_ONE_ATTEMPT = READ.with_max_attempts(1)

_PACING: Mapping[BoardProvider, float] = {
    BoardProvider.GREENHOUSE: 0.5,
    BoardProvider.LEVER: 0.5,
    BoardProvider.ASHBY: 0.5,
    BoardProvider.WORKDAY: 1.0,
}


class PublicBoardProbe:
    """`BoardProbe` over the four providers' public read APIs."""

    def __init__(
        self,
        *,
        client: httpx.AsyncClient | None = None,
        timeout: float = PROBE_TIMEOUT_SECONDS,
        min_interval: float | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ):
        """One `ProviderHttp` per provider; `client` and `min_interval` are for tests."""
        self.http: dict[BoardProvider, ProviderHttp] = {
            provider: ProviderHttp(
                provider.value,
                client=client,
                timeout=timeout,
                min_interval=_PACING[provider] if min_interval is None else min_interval,
                retry_policy=_ONE_ATTEMPT,
                sleep=sleep,
            )
            for provider in BoardProvider
        }

    async def probe(self, provider: BoardProvider, token: str) -> BoardProbeResult | None:
        """The board's details, `None` if the provider has no such board.

        Raises `BoardUnreachable` if the provider could not be asked, and
        `ValidationFailed` for a token that is not even shaped like one.
        """
        provider = BoardProvider(provider)
        token = normalize_token(provider, token)
        try:
            body = await self._read(provider, token)
        except ProviderUnavailable as exc:
            if exc.status_code is not None and 400 <= exc.status_code < 500:
                if exc.status_code != 429:
                    return None
            raise BoardUnreachable(
                f"could not ask {provider.value} about board '{token}': {exc.message}"
            ) from exc
        if body is None:  # a 404
            return None
        return _result(provider, body)

    async def resolve(self, company: str) -> list[BoardCandidate]:
        """Every board the providers answer for `company`'s candidate slugs.

        Raises `BoardUnreachable` only when no provider could be asked at
        all; a provider that is down while others answer just finds nothing.
        """
        slugs = candidate_slugs(company)
        plans: dict[BoardProvider, list[str]] = {
            BoardProvider.GREENHOUSE: list(slugs),
            BoardProvider.LEVER: list(slugs),
            BoardProvider.ASHBY: list(slugs),
            BoardProvider.WORKDAY: _workday_keys(slugs[0]),
        }
        outcomes = await asyncio.gather(
            *(self._try_each(provider, tokens) for provider, tokens in plans.items())
        )
        candidates = [candidate for found, _ in outcomes for candidate in found]
        if not candidates and all(unreachable for _, unreachable in outcomes):
            raise BoardUnreachable(
                "no job board provider could be reached to resolve "
                f"'{company}'; check the network and try again"
            )
        return candidates

    async def _try_each(
        self, provider: BoardProvider, tokens: Sequence[str]
    ) -> tuple[list[BoardCandidate], bool]:
        """Probe `tokens` on one provider in turn: what answered, and whether nothing could be asked."""
        found: list[BoardCandidate] = []
        asked = 0
        for token in tokens:
            try:
                result = await self.probe(provider, token)
            except BoardUnreachable as exc:
                logger.info("board resolution: %s", exc.message)
                continue
            except ValidationFailed:
                continue
            asked += 1
            if result is None:
                continue
            found.append(
                BoardCandidate(
                    provider=provider,
                    token=token,
                    company_name=result.company_name,
                    posting_count=result.posting_count,
                    url=board_url(provider, token),
                    requires_terms_acknowledgement=requires_terms_acknowledgement(provider),
                )
            )
        return found, bool(tokens) and asked == 0

    async def _read(self, provider: BoardProvider, token: str) -> Any:
        http = self.http[provider]
        if provider is BoardProvider.GREENHOUSE:
            return await http.get_json(f"{greenhouse.BASE_URL}/{token}")
        if provider is BoardProvider.LEVER:
            return await http.get_json(lever.site_url(token), params={"mode": "json", "limit": "1"})
        if provider is BoardProvider.ASHBY:
            return await http.get_json(f"{ashby.BASE_URL}/{token}")
        site = WorkdaySite(token)
        return await http.query_json(
            f"{site.api_base}/jobs",
            {"appliedFacets": {}, "limit": 1, "offset": 0, "searchText": ""},
        )


def _result(provider: BoardProvider, body: Any) -> BoardProbeResult | None:
    """What a 200 says, or `None` if it is not the shape only a real board answers with."""
    if provider is BoardProvider.GREENHOUSE:
        board = mapping(body)
        name = text(board.get("name"))
        return BoardProbeResult(company_name=name) if name else None
    if provider is BoardProvider.LEVER:
        return BoardProbeResult() if isinstance(body, list) else None
    if provider is BoardProvider.ASHBY:
        jobs = mapping(body).get("jobs")
        if not isinstance(jobs, list):
            return None
        listed = [job for job in items(jobs) if mapping(job).get("isListed") is not False]
        return BoardProbeResult(posting_count=len(listed))
    page = mapping(body)
    if "jobPostings" not in page and "total" not in page:
        return None
    total = number(page.get("total"))
    return BoardProbeResult(posting_count=total)


def _workday_keys(tenant: str) -> list[str]:
    """The Workday sites tried for one candidate tenant."""
    keys: list[str] = []
    for center in WORKDAY_DATA_CENTERS:
        for site in WORKDAY_SITE_NAMES:
            try:
                keys.append(
                    normalize_token(
                        BoardProvider.WORKDAY, f"{tenant}.wd{center}.myworkdayjobs.com/{site}"
                    )
                )
            except ValidationFailed:
                continue
    return keys


__all__ = [
    "PROBE_TIMEOUT_SECONDS",
    "PublicBoardProbe",
    "WORKDAY_DATA_CENTERS",
    "WORKDAY_SITE_NAMES",
]
