"""Greenhouse job-board adapter.

Reads the public Job Board API (`boards-api.greenhouse.io`), which needs no
credential and exposes nothing but published postings. Greenhouse has no
cross-company search: a board belongs to one employer, so this adapter is
configured with the board tokens to watch and filters their postings against
the profile locally.
"""

import logging
import re
from collections.abc import Mapping, Sequence
from typing import Any

import httpx

from personalos.domain.discovery import BoardListing, KnownPostings, version_of
from personalos.domain.job_boards import CrawlRecorder, CrawlStatus
from personalos.domain.job_search import RawPosting, SearchProfile
from personalos.providers.base import ProviderUnavailable, record_crawl
from personalos.providers.http import DEFAULT_TIMEOUT_SECONDS, ProviderHttp
from personalos.providers.text import html_to_text, is_remote, items, mapping, matches, text

logger = logging.getLogger(__name__)

BASE_URL = "https://boards-api.greenhouse.io/v1/boards"

_BOARD_TOKEN = re.compile(r"^[A-Za-z0-9_-]{1,100}$")


class GreenhouseProvider:
    """`JobProvider` over one or more Greenhouse boards.

    `boards` maps a board token (the slug in `boards.greenhouse.io/<token>`) to
    the employer's display name; the API's per-job `company_name` is used when
    present and this is the fallback.
    """

    name = "greenhouse"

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
            raise ValueError("GreenhouseProvider requires at least one board token")
        bad = [token for token in boards if not _BOARD_TOKEN.match(token)]
        if bad:
            raise ValueError(f"invalid greenhouse board token(s): {', '.join(bad)}")
        self.boards = dict(boards)
        self.http = http or ProviderHttp(self.name, client=client, timeout=timeout)
        self.recorder = recorder

    async def search(self, profile: SearchProfile) -> Sequence[RawPosting]:
        """Return postings on the configured boards that match the profile.

        A board that fails is logged and skipped so the others still answer;
        only every board failing is reported as the provider being down.
        """
        postings: list[RawPosting] = []
        failed: list[str] = []
        for token, company in self.boards.items():
            try:
                listing = await list_board(self.http, token, company)
            except ProviderUnavailable:
                logger.warning("greenhouse board '%s' failed during search", token, exc_info=True)
                record_crawl(self.recorder, self.name, token, CrawlStatus.FAILED)
                failed.append(token)
                continue
            record_crawl(
                self.recorder, self.name, token, listing.status, posting_count=listing.posting_count
            )
            postings.extend(raw for raw in listing.postings if matches(raw.payload, profile))
        if failed and len(failed) == len(self.boards):
            raise ProviderUnavailable(f"no greenhouse board answered: {', '.join(failed)}")
        return postings

    async def get_job(self, source_job_id: str) -> RawPosting | None:
        """Fetch one posting by the `<board_token>:<job_id>` id `search` assigned."""
        token, _, job_id = source_job_id.partition(":")
        if token not in self.boards or not job_id.isdigit():
            return None
        job = await self._get(f"{token}/jobs/{job_id}")
        if not isinstance(job, Mapping):
            return None
        return RawPosting(
            provider=self.name, payload=self._to_payload(job, token, self.boards[token])
        )

    async def health_check(self) -> None:
        """List the first board's jobs without their content. Raises if it does not answer."""
        token = next(iter(self.boards))
        await self._get(f"{token}/jobs")

    async def _get(self, path: str, params: dict[str, str] | None = None) -> Any:
        """GET one API path, returning parsed JSON, or `None` on a 404."""
        return await self.http.get_json(f"{BASE_URL}/{path}", params=params)

    @staticmethod
    def _to_payload(job: Mapping[str, Any], token: str, company: str) -> dict[str, Any]:
        """Map a Greenhouse job onto the conventional posting keys."""
        location = text(mapping(job.get("location")).get("name"))
        return {
            # Job ids are only unique within a board.
            "id": f"{token}:{job.get('id')}",
            "title": job.get("title"),
            "company": text(job.get("company_name")) or company,
            "location": location,
            "url": job.get("absolute_url"),
            "description": html_to_text(text(job.get("content")) or ""),
            "remote": is_remote(location),
            "posted_at": text(job.get("first_published")) or text(job.get("updated_at")),
            "departments": [text(mapping(d).get("name")) for d in items(job.get("departments"))],
            "board_token": token,
        }


#: Most postings one incremental crawl fetches one by one. When more than this
#: are new or changed (a board's first crawl after a big edit), one list
#: request with every posting's content is cheaper for the board than many.
DEFAULT_MAX_DETAILS = 25


async def list_board(
    http: ProviderHttp,
    token: str,
    company: str,
    *,
    known: KnownPostings | None = None,
    max_details: int = DEFAULT_MAX_DETAILS,
) -> BoardListing:
    """Every posting on one board, unfiltered.

    Without a seen-set (`known`, or one that knows no posting) this is one
    request for every posting with its content. With one it is incremental:
    the list without content, conditional on the board's validators, then
    one request per posting whose `updated_at` is new or moved -- so a board
    that did not change costs one request and no detail request. More than
    `max_details` changes fall back to the one request with content.

    `NOT_FOUND` when Greenhouse says there is no such board. Raises
    `ProviderUnavailable` when the board could not be read.
    """
    if not _BOARD_TOKEN.match(token):
        raise ValueError(f"invalid greenhouse board token: {token}")
    url = f"{BASE_URL}/{token}/jobs"
    if known is None or not known.seen:
        answer = await http.get_json_conditional(url, params={"content": "true"})
        return _full_listing(answer.body, token, company, answer.etag, answer.last_modified)

    answer = await http.get_json_conditional(
        url, etag=known.etag, last_modified=known.last_modified
    )
    if answer.not_modified:
        return BoardListing(
            CrawlStatus.OK,
            not_modified=True,
            etag=answer.etag or known.etag,
            last_modified=answer.last_modified or known.last_modified,
        )
    if answer.body is None:
        return BoardListing(CrawlStatus.NOT_FOUND)
    jobs = [mapping(job) for job in items(mapping(answer.body).get("jobs"))]
    listed: dict[str, str | None] = {
        f"{token}:{job.get('id')}": _version(job) for job in jobs if job.get("id") is not None
    }
    stale = [job for job in jobs if known.version(f"{token}:{job.get('id')}") != _version(job)]
    if len(stale) > max_details:
        full = await http.get_json_conditional(url, params={"content": "true"})
        return _full_listing(
            full.body, token, company, answer.etag, answer.last_modified, known=known
        )

    postings: list[RawPosting] = []
    for job in stale:
        source_job_id = f"{token}:{job.get('id')}"
        try:
            detail = await http.get_json(f"{url}/{job.get('id')}")
        except ProviderUnavailable:
            logger.warning("greenhouse posting '%s' failed to load", source_job_id)
            listed[source_job_id] = None  # seen, but fetched again next time
            continue
        if not isinstance(detail, Mapping):
            # Taken down between the list and the detail: not listed after all.
            listed.pop(source_job_id, None)
            continue
        postings.append(
            RawPosting(
                provider=GreenhouseProvider.name,
                payload=GreenhouseProvider._to_payload(detail, token, company),
            )
        )
    return BoardListing(
        CrawlStatus.OK,
        tuple(postings),
        posting_count=len(jobs),
        listed=listed,
        etag=answer.etag,
        last_modified=answer.last_modified,
    )


def _full_listing(
    body: Any,
    token: str,
    company: str,
    etag: str | None,
    last_modified: str | None,
    *,
    known: KnownPostings | None = None,
) -> BoardListing:
    """A listing from one request with every posting's content.

    With `known`, only the postings whose version moved are returned for
    normalizing; every one is listed either way.
    """
    if body is None:
        return BoardListing(CrawlStatus.NOT_FOUND)
    jobs = [mapping(job) for job in items(mapping(body).get("jobs"))]
    listed: dict[str, str | None] = {}
    postings: list[RawPosting] = []
    for job in jobs:
        source_job_id = f"{token}:{job.get('id')}"
        listed[source_job_id] = _version(job)
        if known is not None and known.version(source_job_id) == listed[source_job_id]:
            continue
        postings.append(
            RawPosting(
                provider=GreenhouseProvider.name,
                payload=GreenhouseProvider._to_payload(job, token, company),
            )
        )
    return BoardListing(
        CrawlStatus.OK,
        tuple(postings),
        posting_count=len(jobs),
        listed=listed,
        etag=etag,
        last_modified=last_modified,
    )


def _version(job: Mapping[str, Any]) -> str:
    """A job's version: its `updated_at`, else a digest of its list entry without content."""
    updated = text(job.get("updated_at"))
    if updated:
        return updated
    return version_of({key: value for key, value in job.items() if key != "content"})


__all__ = ["GreenhouseProvider", "html_to_text", "list_board", "BASE_URL"]
