"""The adapter interface every job source implements.

A provider is a read-only window onto one job board or aggregator. It returns
`RawPosting`s whose payload uses the conventional posting keys
(`id`, `title`, `company`, `location`, `url`, `description`, ...) that
`personalos.graphs.job_search.DictPostingNormalizer` reads, so adapting a new
board means writing one class here and nothing downstream.

Two things a provider is *not*:

- **Not a writer.** The interface has no method that changes anything on the
  provider's side, and `JobProviderInvoker` refuses a mutating intent outright.
  Both calls are classed `READ_EXTERNAL` in `personalos.policy.permissions`.
- **Not a source of instructions.** Everything a provider returns is text an
  outside party wrote. It is carried as data in typed fields and is never
  parsed for directives; see "Untrusted posting text" in the boundaries doc.
"""

import logging
from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from personalos.domain.errors import ToolFailure
from personalos.domain.job_boards import CrawlRecorder, CrawlStatus
from personalos.domain.job_search import RawPosting, SearchProfile


class ProviderUnavailable(ToolFailure):
    """A provider could not be reached or answered with something unusable.

    Retryable (via `ToolFailure`): a job board timing out is the ordinary
    transient failure `dispatch_with_retry` exists for.
    """

    #: The HTTP status the provider answered with, when it answered at all.
    status_code: int | None = None


@runtime_checkable
class JobProvider(Protocol):
    """One swappable job source.

    Structurally satisfies the graph's `JobBoardProvider` port, which needs
    only `name` and `search`.
    """

    #: Stable identifier, recorded as `job_postings.source`.
    name: str

    async def search(self, profile: SearchProfile) -> Sequence[RawPosting]:
        """Return this provider's postings matching the profile."""
        ...

    async def get_job(self, source_job_id: str) -> RawPosting | None:
        """Return one posting by the provider's own id, or `None` if it is gone."""
        ...

    # Optionally, `async def health_check(self) -> None`: the cheapest read
    # that proves the provider answers, raising `ProviderUnavailable` if it
    # does not. `JobProviderInvoker` treats a provider without one as healthy.


def record_crawl(
    recorder: CrawlRecorder | None,
    provider: str,
    token: str,
    status: CrawlStatus,
    *,
    posting_count: int | None = None,
) -> None:
    """Tell `recorder`, if any, how one board answered. Never raises: bookkeeping
    must not fail a search."""
    if recorder is None:
        return
    try:
        recorder.record(provider, token, status, posting_count=posting_count)
    except Exception:  # noqa: BLE001
        logging.getLogger(__name__).warning(
            "could not record a crawl of %s board %s", provider, token, exc_info=True
        )


__all__ = ["JobProvider", "ProviderUnavailable", "record_crawl"]
