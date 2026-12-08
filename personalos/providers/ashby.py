"""Ashby job-board adapter.

Reads Ashby's public Job Postings API
(`api.ashbyhq.com/posting-api/job-board/<board>`), the documented,
unauthenticated feed behind `jobs.ashbyhq.com/<board>`. It returns one
employer's published postings in a single response and has no write surface.
There is no per-posting endpoint and no text search, so `get_job` re-reads the
board and `search` filters locally.

A posting with `isListed: false` is reachable by direct link but was not
advertised; it is dropped, since the employer chose not to publish it.
"""

import logging
import re
from collections.abc import Mapping, Sequence
from typing import Any

import httpx

from personalos.domain.discovery import BoardListing, KnownPostings
from personalos.domain.job_boards import CrawlRecorder, CrawlStatus
from personalos.domain.job_search import RawPosting, SearchProfile
from personalos.providers.base import ProviderUnavailable, record_crawl
from personalos.providers.http import DEFAULT_TIMEOUT_SECONDS, ProviderHttp
from personalos.providers.listing import inline_listing, not_modified_listing
from personalos.providers.text import (
    html_to_text,
    is_remote,
    items,
    mapping,
    matches,
    number,
    text,
    unique,
)

logger = logging.getLogger(__name__)

BASE_URL = "https://api.ashbyhq.com/posting-api/job-board"

_BOARD = re.compile(r"^[A-Za-z0-9._-]{1,100}$")
_POSTING_ID = re.compile(r"^[0-9a-fA-F-]{8,64}$")
#: Ashby's compensation `interval` for an annual figure.
_ANNUAL = "1 YEAR"


class AshbyProvider:
    """`JobProvider` over one or more Ashby job boards.

    `boards` maps a board name (the slug in `jobs.ashbyhq.com/<board>`) to the
    employer's display name; the API carries no company name of its own.
    """

    name = "ashby"

    def __init__(
        self,
        boards: Mapping[str, str],
        *,
        client: httpx.AsyncClient | None = None,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        http: ProviderHttp | None = None,
        recorder: CrawlRecorder | None = None,
    ):
        """Take the boards to watch, and optionally a client or HTTP layer to reuse.

        `recorder` is told how each board answered during a search.
        """
        if not boards:
            raise ValueError("AshbyProvider requires at least one board")
        bad = [board for board in boards if not _BOARD.match(board)]
        if bad:
            raise ValueError(f"invalid ashby board name(s): {', '.join(bad)}")
        self.boards = dict(boards)
        self.http = http or ProviderHttp(self.name, client=client, timeout=timeout)
        self.recorder = recorder

    async def search(self, profile: SearchProfile) -> Sequence[RawPosting]:
        """Return listed postings on the configured boards that match the profile.

        A board that fails is logged and skipped; only every board failing is
        reported as the provider being down.
        """
        postings: list[RawPosting] = []
        failed: list[str] = []
        for board, company in self.boards.items():
            try:
                listing = await list_board(self.http, board, company)
            except ProviderUnavailable:
                logger.warning("ashby board '%s' failed during search", board, exc_info=True)
                record_crawl(self.recorder, self.name, board, CrawlStatus.FAILED)
                failed.append(board)
                continue
            record_crawl(
                self.recorder, self.name, board, listing.status, posting_count=listing.posting_count
            )
            postings.extend(raw for raw in listing.postings if matches(raw.payload, profile))
        if failed and len(failed) == len(self.boards):
            raise ProviderUnavailable(f"no ashby board answered: {', '.join(failed)}")
        return postings

    async def get_job(self, source_job_id: str) -> RawPosting | None:
        """Find one posting by the `<board>:<posting_id>` id `search` assigned."""
        board, _, posting_id = source_job_id.partition(":")
        if board not in self.boards or not _POSTING_ID.match(posting_id):
            return None
        for job in await self._jobs(board) or []:
            if job.get("id") == posting_id:
                return RawPosting(
                    provider=self.name, payload=self._to_payload(job, board, self.boards[board])
                )
        return None

    async def health_check(self) -> None:
        """Read the first board's listing. Raises if it does not answer."""
        await self.http.get_json(f"{BASE_URL}/{next(iter(self.boards))}")

    async def _jobs(self, board: str) -> list[Mapping[str, Any]] | None:
        """The board's listed postings, as objects; `None` if there is no such board."""
        return await _listed_jobs(self.http, board)

    @staticmethod
    def _to_payload(job: Mapping[str, Any], board: str, company: str) -> dict[str, Any]:
        """Map an Ashby posting onto the conventional posting keys."""
        location = text(job.get("location"))
        secondary = [text(mapping(s).get("location")) for s in items(job.get("secondaryLocations"))]
        workplace = text(job.get("workplaceType"))
        salary_min, salary_max, currency = _annual_salary(mapping(job.get("compensation")))
        description = html_to_text(text(job.get("descriptionHtml")) or "")
        return {
            "id": f"{board}:{job.get('id')}",
            "title": job.get("title"),
            "company": company,
            "location": location,
            "locations": unique([location, *secondary]),
            "url": job.get("jobUrl"),
            "apply_url": text(job.get("applyUrl")),
            "description": description or (text(job.get("descriptionPlain")) or "").strip(),
            "remote": is_remote(job.get("isRemote"), workplace, location),
            "workplace_type": workplace,
            "employment_type": text(job.get("employmentType")),
            "posted_at": text(job.get("publishedAt")),
            "salary_min": salary_min,
            "salary_max": salary_max,
            "salary_currency": currency,
            "departments": unique([text(job.get("department")), text(job.get("team"))]),
            "board": board,
        }


async def _listed_jobs(http: ProviderHttp, board: str) -> list[Mapping[str, Any]] | None:
    """A board's listed postings, as objects; `None` if there is no such board."""
    body = await http.get_json(f"{BASE_URL}/{board}", params={"includeCompensation": "true"})
    if body is None:
        return None
    return _listed(body)


def _listed(body: Any) -> list[Mapping[str, Any]]:
    jobs = (mapping(job) for job in items(mapping(body).get("jobs")))
    return [job for job in jobs if job and job.get("isListed") is not False]


async def list_board(
    http: ProviderHttp, board: str, company: str, *, known: KnownPostings | None = None
) -> BoardListing:
    """Every listed posting on one Ashby board, unfiltered.

    One request, conditional on the board's validators when `known` has any.
    With `known`, only postings whose entry changed are returned; every one
    is listed. `NOT_FOUND` when Ashby says there is no such board. Raises
    `ProviderUnavailable` when the board could not be read.
    """
    if not _BOARD.match(board):
        raise ValueError(f"invalid ashby board name: {board}")
    answer = await http.get_json_conditional(
        f"{BASE_URL}/{board}",
        params={"includeCompensation": "true"},
        etag=known.etag if known else None,
        last_modified=known.last_modified if known else None,
    )
    if answer.not_modified and known is not None:
        return not_modified_listing(known, answer.etag, answer.last_modified)
    if answer.body is None:
        return BoardListing(CrawlStatus.NOT_FOUND)
    return inline_listing(
        AshbyProvider.name,
        _listed(answer.body),
        lambda job: AshbyProvider._to_payload(job, board, company),
        known=known,
        etag=answer.etag,
        last_modified=answer.last_modified,
    )


def _annual_salary(compensation: Mapping[str, Any]) -> tuple[int | None, int | None, str | None]:
    """The annual salary range from `summaryComponents`, if the board shows one."""
    for component in items(compensation.get("summaryComponents")):
        component = mapping(component)
        if component.get("compensationType") == "Salary" and component.get("interval") == _ANNUAL:
            return (
                number(component.get("minValue")),
                number(component.get("maxValue")),
                text(component.get("currencyCode")),
            )
    return None, None, None


__all__ = ["AshbyProvider", "BASE_URL", "list_board"]
