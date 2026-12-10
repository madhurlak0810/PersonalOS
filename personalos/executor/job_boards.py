"""Adding, listing, enabling, disabling and removing job boards, and finding them by company.

`JobBoardRegistry` is what `personalos.cli boards` and `/v1/boards` both
call, so the two cannot disagree about the rules:

- **Nothing is stored that the provider did not confirm.** `add` normalizes
  the token, refuses a duplicate without asking the network, then reads the
  board once through the `BoardProbe` port. An invalid token or an
  unreachable provider is refused with a message saying which, and the table
  is not touched.
- **Workday needs a person's acknowledgement.** Adding or enabling a Workday
  site requires `acknowledge_terms`: that someone checked that site's
  `robots.txt` and terms. It is stored on the row (who, and when).
- **Changing a board is scoped.** An actor may enable, disable or remove the
  boards it added; `include_unowned` (an `admin` token, or the CLI acting for
  the install) may change any, including the ones seeded from the
  environment.
- **A degraded board can be re-validated.** `revalidate` reads it once more
  and records what the provider said (`personalos.domain.board_health`).
- **Resolution only proposes.** `resolve` returns candidates; nothing is
  added until a person confirms one with `add`.

This is configuration a person performs, like connecting a Google account
(`executor.google_connect`), so the probe is not a workflow tool intent: it
runs only when a person asks, reads one public URL per check, and writes
nothing anywhere but this table.
"""

from collections.abc import Iterable

from personalos.domain.errors import Conflict, NotFound, ValidationFailed
from personalos.domain.job_boards import (
    BoardCandidate,
    BoardProbe,
    BoardProvider,
    BoardSeed,
    JobBoard,
    JobBoardInput,
    SeedReport,
    normalize_token,
    requires_terms_acknowledgement,
    robots_url,
)
from personalos.domain.ownership import Access, ActorScope
from personalos.persistence.job_boards import SqlJobBoardStore


class JobBoardRegistry:
    """The job board registry: a store and the probe that vouches for what goes in it."""

    def __init__(self, store: SqlJobBoardStore, probe: BoardProbe):
        """Take the `job_boards` store and the provider probe."""
        self.store = store
        self.probe = probe

    def boards(
        self, *, provider: BoardProvider | None = None, enabled_only: bool = False
    ) -> list[JobBoard]:
        """Every registered board."""
        return self.store.boards(provider=provider, enabled_only=enabled_only)

    async def add(self, board: JobBoardInput, *, access: ActorScope) -> JobBoard:
        """Validate `board` against its provider and store it, added by `access`'s actor.

        Raises `ValidationFailed` for a malformed or invalid token or a
        Workday site without the acknowledgement, `Conflict` for a board
        already registered, and `BoardUnreachable` when the provider could not
        be asked. In every case nothing is stored.
        """
        token = normalize_token(board.provider, board.token)
        if (
            requires_terms_acknowledgement(board.provider)
            and board.enabled
            and not board.acknowledge_terms
        ):
            raise ValidationFailed(
                f"{board.provider.value} sites are opt-in per employer: check "
                f"{robots_url(board.provider, token)} and the site's terms, then add it again "
                f'acknowledging that you have (--acknowledge-terms, or "acknowledge_terms": true)'
            )
        existing = self.store.find(board.provider, token)
        if existing is not None:
            raise Conflict(
                f"{board.provider.value} board '{token}' is already registered (id {existing.id})"
            )
        result = await self.probe.probe(board.provider, token)
        if result is None:
            raise ValidationFailed(
                f"{board.provider.value} has no board '{token}': its public API answered that "
                f"it does not exist. Check the token (try `boards resolve <company>`)."
            )
        company = (board.company or "").strip() or result.company_name or token
        return self.store.create(
            provider=board.provider,
            token=token,
            company=company,
            added_by=access.actor_id,
            enabled=board.enabled,
            crawl_interval_seconds=board.crawl_interval_seconds,
            posting_count=result.posting_count,
            terms_acknowledged=board.acknowledge_terms
            and requires_terms_acknowledgement(board.provider),
        )

    def enable(
        self,
        board_id: int,
        *,
        access: Access,
        include_unowned: bool = False,
        acknowledge_terms: bool = False,
    ) -> JobBoard:
        """Turn a board on. A Workday board needs the acknowledgement, once."""
        return self.store.set_enabled(
            board_id,
            True,
            access=access,
            include_unowned=include_unowned,
            acknowledge_terms=acknowledge_terms,
        )

    def disable(self, board_id: int, *, access: Access, include_unowned: bool = False) -> JobBoard:
        """Turn a board off; it stays registered with its history."""
        return self.store.set_enabled(
            board_id, False, access=access, include_unowned=include_unowned
        )

    def remove(self, board_id: int, *, access: Access, include_unowned: bool = False) -> JobBoard:
        """Forget a board. One still named in the environment comes back on the next seed."""
        return self.store.remove(board_id, access=access, include_unowned=include_unowned)

    async def revalidate(
        self, board_id: int, *, access: Access, include_unowned: bool = False
    ) -> JobBoard:
        """Ask the provider about a registered board again, and record the answer.

        The remedy offered for a degraded board (`personalos.domain.board_health`).
        A board that answers has its failures cleared and is crawled afresh
        on its next turn; one the provider no longer has is marked
        `not_found`. Raises `NotFound` for a board the caller may not manage,
        and `BoardUnreachable` (nothing recorded) when the provider could not
        be asked.
        """
        board = self.store.get(board_id)
        if board is None:
            raise NotFound(f"job board {board_id} not found")
        result = await self.probe.probe(board.provider, board.token)
        return self.store.revalidated(
            board_id,
            found=result is not None,
            posting_count=result.posting_count if result is not None else None,
            access=access,
            include_unowned=include_unowned,
        )

    def seed(self, seeds: Iterable[BoardSeed]) -> SeedReport:
        """Import the environment's boards, once (`SqlJobBoardStore.seed`)."""
        return self.store.seed(seeds)

    async def resolve(self, company: str) -> list[BoardCandidate]:
        """Candidate boards for `company`, each marked if it is already registered."""
        candidates = await self.probe.resolve(company)
        return [
            candidate.model_copy(
                update={
                    "registered": self.store.find(candidate.provider, candidate.token) is not None
                }
            )
            for candidate in candidates
        ]


__all__ = ["JobBoardRegistry"]
