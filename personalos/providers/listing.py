"""Building a `BoardListing` from a board whose list already carries every posting's content.

Lever and Ashby answer one request with every posting, text included, so an
incremental crawl of them costs no detail request at all. What it still
saves is the rest of the crawl's work: a posting whose list entry has not
changed since the last crawl is listed (its `last_seen_at` moves) but not
returned for normalizing, requirement extraction and writing.
"""

from collections.abc import Callable, Iterable, Mapping
from typing import Any

from personalos.domain.discovery import BoardListing, KnownPostings, version_of
from personalos.domain.job_boards import CrawlStatus
from personalos.domain.job_search import RawPosting


def inline_listing(
    provider: str,
    jobs: Iterable[Mapping[str, Any]],
    to_payload: Callable[[Mapping[str, Any]], dict[str, Any]],
    *,
    known: KnownPostings | None,
    etag: str | None = None,
    last_modified: str | None = None,
) -> BoardListing:
    """Every job listed, versioned by a digest of its entry; only the new or changed returned."""
    listed: dict[str, str | None] = {}
    postings: list[RawPosting] = []
    count = 0
    for job in jobs:
        count += 1
        payload = to_payload(job)
        source_job_id = str(payload.get("id"))
        version = version_of(job)
        listed[source_job_id] = version
        if known is not None and known.version(source_job_id) == version:
            continue
        postings.append(RawPosting(provider=provider, payload=payload))
    return BoardListing(
        CrawlStatus.OK,
        tuple(postings),
        posting_count=count,
        listed=listed,
        etag=etag,
        last_modified=last_modified,
    )


def not_modified_listing(
    known: KnownPostings, etag: str | None, last_modified: str | None
) -> BoardListing:
    """A board that answered `304`: unchanged since its last crawl."""
    return BoardListing(
        CrawlStatus.OK,
        not_modified=True,
        etag=etag or known.etag,
        last_modified=last_modified or known.last_modified,
    )


__all__ = ["inline_listing", "not_modified_listing"]
