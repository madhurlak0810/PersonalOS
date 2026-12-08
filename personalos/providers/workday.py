"""Workday career-site adapter. Opt-in; read the risk note before enabling it.

**What it reads.** Every Workday-hosted careers page
(`<tenant>.wd<N>.myworkdayjobs.com/<site>`) is rendered from a JSON endpoint
under `/wday/cxs/<tenant>/<site>/`: a POST to `jobs` searches (criteria in the
body, at most 20 results a page) and a GET to `job/<path>` returns one
posting. Both are unauthenticated and serve exactly what the public page
shows. This adapter uses those two calls and nothing else.

**Why it is opt-in.** Unlike Greenhouse, Lever and Ashby, Workday does not
*publish* this as a developer API: it is the career site's own backend,
undocumented, unversioned, and free to change without notice. Workday's
documented APIs (REST/SOAP) are for a tenant's own integrations and need that
tenant's credentials, so they are not an option for a job seeker. Reading the
endpoint the public page reads -- at a human pace, read-only, only for
employers the user names -- is the narrowest compliant-looking path there is,
but it is the user's call per employer, which is why nothing is watched until
a person registers a site and acknowledges they checked its `robots.txt` and
terms (`personalos.cli boards add workday ... --acknowledge-terms`; a site
seeded from `WORKDAY_SITES` is imported disabled until then). See "Job board coverage" in `docs/ARCHITECTURE_BOUNDARIES.md`.

**Why it is slow on purpose.** Search results carry no description, so every
candidate costs one more request. The adapter searches only on the profile's
target roles (or its keywords when it has none), stops after `max_pages`
pages per query, fetches at most `max_details` postings per site, and paces
every request through the shared `ProviderHttp` limiter (one second apart by
default).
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

#: Workday caps a search page at 20 results.
PAGE_SIZE = 20
DEFAULT_MAX_PAGES = 5
DEFAULT_MAX_DETAILS = 50
DEFAULT_MIN_INTERVAL_SECONDS = 1.0

_HOST = re.compile(r"^[a-z0-9-]{1,63}\.wd\d{1,3}\.myworkdayjobs\.com$")
_SITE = re.compile(r"^[A-Za-z0-9_-]{1,100}$")
#: A posting's `externalPath`: `/job/<location>/<slug>_<req id>`.
_EXTERNAL_PATH = re.compile(r"^/job(?:/[A-Za-z0-9._~%()+,'-]{1,200}){1,4}$")


class WorkdaySite:
    """One career site: `<host>/<site>`, e.g. `acme.wd5.myworkdayjobs.com/AcmeCareers`."""

    def __init__(self, key: str):
        """Parse and validate a `WORKDAY_SITES` key."""
        host, _, site = key.partition("/")
        host = host.lower()
        if not _HOST.match(host) or not _SITE.match(site):
            raise ValueError(
                f"invalid workday site '{key}': expected '<tenant>.wd<N>.myworkdayjobs.com/<site>'"
            )
        self.key = f"{host}/{site}"
        self.host = host
        self.site = site
        self.tenant = host.split(".", 1)[0]

    @property
    def api_base(self) -> str:
        """Root of the site's career-site JSON endpoint."""
        return f"https://{self.host}/wday/cxs/{self.tenant}/{self.site}"


class WorkdayProvider:
    """`JobProvider` over one or more Workday career sites.

    `sites` maps a `<host>/<site>` key to the employer's display name. The
    posting's `hiringOrganization` is often a legal entity ("XY00 Acme
    Holdings B.V.") rather than the brand, so the configured name is used.
    """

    name = "workday"

    def __init__(
        self,
        sites: Mapping[str, str],
        *,
        client: httpx.AsyncClient | None = None,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        http: ProviderHttp | None = None,
        max_pages: int = DEFAULT_MAX_PAGES,
        max_details: int = DEFAULT_MAX_DETAILS,
        recorder: CrawlRecorder | None = None,
    ):
        """Take the sites to watch, the request budget, and optionally an HTTP layer."""
        if not sites:
            raise ValueError("WorkdayProvider requires at least one site")
        if max_pages < 1 or max_details < 1:
            raise ValueError("max_pages and max_details must be at least 1")
        parsed = [(WorkdaySite(key), company) for key, company in sites.items()]
        self.sites: dict[str, tuple[WorkdaySite, str]] = {
            site.key: (site, company) for site, company in parsed
        }
        self.max_pages = max_pages
        self.recorder = recorder
        self.max_details = max_details
        self.http = http or ProviderHttp(
            self.name, client=client, timeout=timeout, min_interval=DEFAULT_MIN_INTERVAL_SECONDS
        )

    async def search(self, profile: SearchProfile) -> Sequence[RawPosting]:
        """Return postings on the configured sites that match the profile.

        A site whose search fails is logged and skipped; only every site
        failing is reported as the provider being down. A single posting that
        fails to load is skipped without failing its site.
        """
        postings: list[RawPosting] = []
        failed: list[str] = []
        for site, company in self.sites.values():
            try:
                listing = await list_site(
                    self.http,
                    site.key,
                    company,
                    queries=_queries(profile),
                    max_pages=self.max_pages,
                    max_details=self.max_details,
                )
            except ProviderUnavailable:
                logger.warning("workday site '%s' failed during search", site.key, exc_info=True)
                record_crawl(self.recorder, self.name, site.key, CrawlStatus.FAILED)
                failed.append(site.key)
                continue
            # A search is filtered by the profile, so it says nothing of the
            # site's total: only that it answered.
            record_crawl(self.recorder, self.name, site.key, CrawlStatus.OK)
            postings.extend(raw for raw in listing.postings if matches(raw.payload, profile))
        if failed and len(failed) == len(self.sites):
            raise ProviderUnavailable(f"no workday site answered: {', '.join(failed)}")
        return postings

    async def get_job(self, source_job_id: str) -> RawPosting | None:
        """Fetch one posting by the `<host>/<site>:<externalPath>` id `search` assigned."""
        key, _, path = source_job_id.partition(":")
        entry = self.sites.get(key)
        if entry is None or not _valid_path(path):
            return None
        site, company = entry
        payload = await self._payload(site, company, path)
        return RawPosting(provider=self.name, payload=payload) if payload else None

    async def health_check(self) -> None:
        """Ask the first site for one posting. Raises if it does not answer."""
        site, _ = next(iter(self.sites.values()))
        await self.http.query_json(
            f"{site.api_base}/jobs",
            {"appliedFacets": {}, "limit": 1, "offset": 0, "searchText": ""},
        )

    async def _search_paths(self, site: WorkdaySite, queries: Sequence[str]) -> list[str]:
        """Every posting path the queries find, first occurrence kept, in order."""
        return await _search_paths(self.http, site, queries, self.max_pages)

    async def _payload(self, site: WorkdaySite, company: str, path: str) -> dict[str, Any] | None:
        return await _payload(self.http, site, company, path)

    @staticmethod
    def _to_payload(
        info: Mapping[str, Any], site: WorkdaySite, company: str, path: str
    ) -> dict[str, Any]:
        """Map a Workday `jobPostingInfo` onto the conventional posting keys."""
        location = text(info.get("location"))
        additional = [text(value) for value in items(info.get("additionalLocations"))]
        remote_type = text(info.get("remoteType"))
        return {
            # The external path is the only handle the detail endpoint takes.
            "id": f"{site.key}:{path}",
            "title": info.get("title"),
            "company": company,
            "location": location,
            "locations": unique([location, *additional]),
            "url": info.get("externalUrl"),
            "description": html_to_text(text(info.get("jobDescription")) or ""),
            "remote": is_remote(location, remote_type),
            "workplace_type": remote_type,
            "employment_type": text(info.get("timeType")),
            "posted_at": text(info.get("startDate")),
            "requisition_id": text(info.get("jobReqId")),
            "site": site.key,
        }


#: Most known postings one crawl re-checks one by one when its searches did
#: not list them. Searches are capped and shaped by the profiles' queries, so
#: a posting they miss may simply not have matched; the detail request is
#: what says whether it was taken down.
DEFAULT_MAX_RECHECKS = 20


async def list_site(
    http: ProviderHttp,
    key: str,
    company: str,
    *,
    queries: Sequence[str] = (),
    max_pages: int = DEFAULT_MAX_PAGES,
    max_details: int = DEFAULT_MAX_DETAILS,
    known: KnownPostings | None = None,
    max_rechecks: int = DEFAULT_MAX_RECHECKS,
) -> BoardListing:
    """The postings one career site's searches find, up to the caps, unfiltered.

    Each query reads at most `max_pages` pages. Search results carry no
    description, so each posting costs a detail request -- but only a posting
    that is new, or whose search entry changed since the last crawl
    (`known`), and at most `max_details` of them. No queries is one empty
    search: the site's newest postings. A posting that fails to load is
    skipped; the search failing raises `ProviderUnavailable`.

    The listing is `complete` only when one empty search was read to its
    end. Otherwise a known posting the searches did not list is re-checked
    (up to `max_rechecks`): listed again if it is still up, `gone` if it was
    taken down, and left alone if it could not be checked.
    """
    if max_pages < 1 or max_details < 1:
        raise ValueError("max_pages and max_details must be at least 1")
    site = WorkdaySite(key)
    texts = unique([query.strip() for query in queries]) or [""]
    entries, truncated = await _search_entries(http, site, texts, max_pages)
    listed: dict[str, str | None] = {}
    postings: list[RawPosting] = []
    details = 0
    for path, entry in entries.items():
        source_job_id = f"{site.key}:{path}"
        version = _entry_version(entry)
        if known is not None and known.version(source_job_id) == version:
            listed[source_job_id] = version
            continue
        if details >= max_details:
            continue  # over the budget: not fetched, so not counted as seen either
        details += 1
        try:
            payload = await _payload(http, site, company, path)
        except ProviderUnavailable:
            logger.warning("workday posting '%s%s' failed to load", site.key, path)
            listed[source_job_id] = None
            continue
        if payload is not None:
            listed[source_job_id] = version
            postings.append(RawPosting(provider=WorkdayProvider.name, payload=payload))

    complete = texts == [""] and not truncated
    gone: list[str] = []
    if not complete and known is not None:
        gone = await _recheck(http, site, company, known, listed, max_rechecks)
    return BoardListing(
        CrawlStatus.OK, tuple(postings), listed=listed, complete=complete, gone=tuple(gone)
    )


async def _recheck(
    http: ProviderHttp,
    site: WorkdaySite,
    company: str,
    known: KnownPostings,
    listed: dict[str, str | None],
    max_rechecks: int,
) -> list[str]:
    """Re-check known postings the searches did not list, one detail request each.

    One still up is added to `listed` (at its known version); one taken down
    is returned as gone; one that could not be checked is neither.
    """
    prefix = f"{site.key}:"
    unlisted = [key for key in known.seen if key.startswith(prefix) and key not in listed]
    gone: list[str] = []
    for source_job_id in unlisted[:max_rechecks]:
        path = source_job_id.removeprefix(prefix)
        if not _valid_path(path):
            continue
        try:
            payload = await _payload(http, site, company, path)
        except ProviderUnavailable:
            continue
        if payload is None:
            gone.append(source_job_id)
        else:
            listed[source_job_id] = known.version(source_job_id)
    return gone


async def _search_paths(
    http: ProviderHttp, site: WorkdaySite, queries: Sequence[str], max_pages: int
) -> list[str]:
    """Every posting path the queries find, first occurrence kept, in order."""
    entries, _ = await _search_entries(http, site, queries, max_pages)
    return list(entries)


async def _search_entries(
    http: ProviderHttp, site: WorkdaySite, queries: Sequence[str], max_pages: int
) -> tuple[dict[str, Mapping[str, Any]], bool]:
    """Every posting the queries find, by path, first occurrence kept, in order.

    Also says whether any query stopped at `max_pages` with more left to read.
    """
    entries: dict[str, Mapping[str, Any]] = {}
    truncated = False
    for query in queries:
        for page in range(max_pages):
            offset = page * PAGE_SIZE
            body = mapping(
                await http.query_json(
                    f"{site.api_base}/jobs",
                    {
                        "appliedFacets": {},
                        "limit": PAGE_SIZE,
                        "offset": offset,
                        "searchText": query,
                    },
                )
            )
            found = items(body.get("jobPostings"))
            for job in found:
                job = mapping(job)
                path = text(job.get("externalPath"))
                if path and _valid_path(path):
                    entries.setdefault(path, job)
            total = number(body.get("total"))
            if len(found) < PAGE_SIZE or (total is not None and offset + PAGE_SIZE >= total):
                break
        else:
            truncated = True
    return entries, truncated


def _entry_version(entry: Mapping[str, Any]) -> str:
    """A search entry's version: a digest of it, minus `postedOn`.

    `postedOn` is relative ("Posted 3 Days Ago") and moves every day on its
    own; anything else in the entry moving is the posting changing.
    """
    return version_of({key: value for key, value in entry.items() if key != "postedOn"})


async def _payload(
    http: ProviderHttp, site: WorkdaySite, company: str, path: str
) -> dict[str, Any] | None:
    body = await http.get_json(f"{site.api_base}{path}")
    info = mapping(mapping(body).get("jobPostingInfo"))
    # `posted: false` is a posting taken down since it was listed.
    if not info or info.get("posted") is False:
        return None
    return WorkdayProvider._to_payload(info, site, company, path)


def _queries(profile: SearchProfile) -> list[str]:
    """The search texts to send: target roles, else keywords, else one empty query."""
    roles = unique([role.strip() for role in profile.target_roles])
    if roles:
        return roles
    keywords = unique([keyword.strip() for keyword in profile.keywords])
    return keywords or [""]


def _valid_path(path: str) -> bool:
    """True for a well-formed `externalPath` that cannot climb out of `job/`."""
    return bool(_EXTERNAL_PATH.match(path)) and not any(
        segment in (".", "..") for segment in path.split("/")
    )


__all__ = ["WorkdayProvider", "WorkdaySite", "PAGE_SIZE", "list_site"]
