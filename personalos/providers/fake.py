"""In-memory job providers and board listers, for tests and for running without a network."""

from collections.abc import Iterable, Sequence
from typing import Any

from personalos.domain.discovery import BoardListing, KnownPostings
from personalos.domain.job_boards import CrawlStatus, JobBoard
from personalos.domain.job_search import RawPosting, SearchProfile
from personalos.providers.base import ProviderUnavailable


class FakeJobProvider:
    """Serves a fixed set of posting payloads and records how it was called."""

    def __init__(self, name: str = "fakeboard", postings: Iterable[dict[str, Any]] = ()):
        """Take posting-shaped payloads; each needs an `id` to be fetchable."""
        self.name = name
        self.postings = [dict(payload) for payload in postings]
        self.search_calls: list[SearchProfile] = []
        self.get_job_calls: list[str] = []
        self.health_calls = 0
        #: Raised by `health_check` while set.
        self.health_error: Exception | None = None

    async def health_check(self) -> None:
        """Answer, or raise `health_error` when a test set one."""
        self.health_calls += 1
        if self.health_error is not None:
            raise self.health_error

    async def search(self, profile: SearchProfile) -> Sequence[RawPosting]:
        """Return every posting; filtering is the pipeline's job, not the fake's."""
        self.search_calls.append(profile)
        return [RawPosting(provider=self.name, payload=dict(p)) for p in self.postings]

    async def get_job(self, source_job_id: str) -> RawPosting | None:
        """Return the posting with this id, or `None`."""
        self.get_job_calls.append(source_job_id)
        for payload in self.postings:
            if str(payload.get("id")) == source_job_id:
                return RawPosting(provider=self.name, payload=dict(payload))
        return None


class FixtureBoardLister:
    """A `BoardLister` serving fixed postings for any registered board, with no network.

    The quick start's worker crawls with it (`apps.worker.fake_providers`), so
    the background crawl, its metrics and the Discovery dashboard work on the
    compose stack. A board whose token starts with `broken` fails as an
    unreachable provider would; one starting with `gone` is not found. Every
    other board lists `postings` copies of `template`, ids scoped to the board.
    """

    def __init__(self, template: Iterable[dict[str, Any]], *, postings: int = 3):
        """Take posting-shaped payloads to serve, `postings` per board."""
        self.template = [dict(payload) for payload in template]
        self.postings = postings
        self.calls: list[str] = []

    async def list_board(
        self,
        board: JobBoard,
        *,
        queries: Sequence[str] = (),
        known: KnownPostings | None = None,
    ) -> BoardListing:
        """The board's fixed postings, or the failure its token asks for."""
        self.calls.append(board.token)
        if board.token.startswith("broken"):
            raise ProviderUnavailable(
                f"{board.provider.value} board {board.token} answered HTTP 503"
            )
        if board.token.startswith("gone"):
            return BoardListing(CrawlStatus.NOT_FOUND)
        postings = []
        for k in range(self.postings):
            payload = dict(self.template[k % len(self.template)]) if self.template else {}
            payload.update(
                id=f"{board.token}-{k}",
                company=board.company,
                board_token=board.token,
            )
            postings.append(RawPosting(provider=board.provider.value, payload=payload))
        return BoardListing(CrawlStatus.OK, postings=tuple(postings), posting_count=len(postings))


__all__ = ["FakeJobProvider", "FixtureBoardLister"]
