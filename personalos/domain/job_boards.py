"""The job board registry: which boards are watched, and what is known about each.

A *board* is one employer's public job listing on one provider: a Greenhouse
board token, a Lever site, an Ashby board, or a Workday career site
(`<tenant>.wd<N>.myworkdayjobs.com/<site>`). Boards are install-wide -- one
row per `(provider, token)` -- and live in the `job_boards` table, not in the
environment. The `GREENHOUSE_BOARDS`, `LEVER_SITES`, `ASHBY_BOARDS` and
`WORKDAY_SITES` settings are only a seed, imported once
(`env_board_seeds`); after that the table is the source of truth.

The rules that hold whatever the caller (CLI, API, seed):

- **A token is validated before it is stored.** `normalize_token` checks its
  shape, and a board added by a person is read once from the provider's
  public API (`BoardProbe`) first; one that does not answer is not stored.
- **Workday is opt-in per employer.** Its career-site endpoint is not a
  published API (see "Job board coverage" in docs/ARCHITECTURE_BOUNDARIES.md),
  so a Workday board is never enabled until a person has acknowledged that
  they checked that site's `robots.txt` and terms. The acknowledgement --
  who, and when -- is stored on the row, and the table refuses an enabled
  Workday row without one.
- **Discovery is a handful of reads against documented APIs.** Given a
  company name, `candidate_slugs` proposes a few likely tokens, and each is
  tried against the providers' public read endpoints. Nothing crawls a
  career page or asks a search engine; what is found is only a candidate
  until a person confirms it.
"""

import re
import unicodedata
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field, computed_field

from personalos.domain.errors import ErrorCode, PersonalOSError, ValidationFailed


class BoardProvider(str, Enum):
    """The job board providers a board can be registered on."""

    GREENHOUSE = "greenhouse"
    LEVER = "lever"
    ASHBY = "ashby"
    WORKDAY = "workday"


class CrawlStatus(str, Enum):
    """How a board answered the last time it was read."""

    #: It answered with its postings.
    OK = "ok"
    #: It was asked and did not answer usably (timeout, 5xx, bad body).
    FAILED = "failed"
    #: The provider says there is no such board: the token is no longer valid.
    NOT_FOUND = "not_found"


#: Who `added_by` names for a board imported from the environment.
SEED_ACTOR = "seed:env"
#: How often a board is meant to be re-read, unless its row says otherwise.
DEFAULT_CRAWL_INTERVAL_SECONDS = 6 * 3600
MIN_CRAWL_INTERVAL_SECONDS = 15 * 60
MAX_CRAWL_INTERVAL_SECONDS = 7 * 24 * 3600

#: The settings each provider's seed is read from, for messages.
SEED_SETTINGS: Mapping[BoardProvider, str] = {
    BoardProvider.GREENHOUSE: "GREENHOUSE_BOARDS",
    BoardProvider.LEVER: "LEVER_SITES",
    BoardProvider.ASHBY: "ASHBY_BOARDS",
    BoardProvider.WORKDAY: "WORKDAY_SITES",
}

_SLUG = re.compile(r"^[A-Za-z0-9_-]{1,100}$")
_ASHBY_SLUG = re.compile(r"^[A-Za-z0-9._-]{1,100}$")
_LEVER_EU_PREFIX = "eu/"
_WORKDAY_HOST = re.compile(r"^[a-z0-9-]{1,63}\.wd\d{1,3}\.myworkdayjobs\.com$")


def requires_terms_acknowledgement(provider: BoardProvider) -> bool:
    """Whether enabling a board on `provider` needs a person's robots.txt/terms check."""
    return provider is BoardProvider.WORKDAY


def normalize_token(provider: BoardProvider | str, token: str) -> str:
    """`token` in its stored form, or `ValidationFailed` saying what shape was expected.

    The stored form is what makes `(provider, token)` unique: surrounding
    space is dropped, and a Workday host is lower-cased (hostnames are not
    case-sensitive; the site path is).
    """
    provider = BoardProvider(provider)
    value = token.strip()
    if provider is BoardProvider.GREENHOUSE:
        if _SLUG.match(value):
            return value
        expected = "the board token from boards.greenhouse.io/<token> (letters, digits, - and _)"
    elif provider is BoardProvider.LEVER:
        if _SLUG.match(value.removeprefix(_LEVER_EU_PREFIX)):
            return value
        expected = "the site from jobs.lever.co/<site>, prefixed 'eu/' for an EU-hosted site"
    elif provider is BoardProvider.ASHBY:
        if _ASHBY_SLUG.match(value):
            return value
        expected = "the board from jobs.ashbyhq.com/<board>"
    else:
        host, _, site = value.partition("/")
        host = host.lower()
        if _WORKDAY_HOST.match(host) and _SLUG.match(site):
            return f"{host}/{site}"
        expected = "'<tenant>.wd<N>.myworkdayjobs.com/<site>'"
    raise ValidationFailed(f"invalid {provider.value} board '{token}': expected {expected}")


def board_url(provider: BoardProvider | str, token: str) -> str:
    """The public page a person would open to see the board's postings."""
    provider = BoardProvider(provider)
    if provider is BoardProvider.GREENHOUSE:
        return f"https://boards.greenhouse.io/{token}"
    if provider is BoardProvider.LEVER:
        if token.startswith(_LEVER_EU_PREFIX):
            return f"https://jobs.eu.lever.co/{token.removeprefix(_LEVER_EU_PREFIX)}"
        return f"https://jobs.lever.co/{token}"
    if provider is BoardProvider.ASHBY:
        return f"https://jobs.ashbyhq.com/{token}"
    return f"https://{token}"


def robots_url(provider: BoardProvider | str, token: str) -> str:
    """The `robots.txt` a person should read before enabling the board."""
    host = board_url(provider, token).split("/")[2]
    return f"https://{host}/robots.txt"


# --- Company name -> candidate slugs ---------------------------------------------

#: Legal-form words dropped from a company name before it becomes a slug.
_LEGAL_SUFFIXES = frozenset(
    {"inc", "incorporated", "llc", "ltd", "limited", "corp", "corporation", "co", "plc", "gmbh"}
)
MAX_CANDIDATE_SLUGS = 4


def candidate_slugs(company: str, *, limit: int = MAX_CANDIDATE_SLUGS) -> list[str]:
    """A few tokens a company's boards are likely to use, most likely first.

    `"Stripe, Inc."` gives `["stripe", "stripe-inc", "stripeinc"]`;
    `"Acme Robotics"` gives `["acmerobotics", "acme-robotics", "acme",
    "acme-robotics-inc"]`. Deliberately few: every one costs a read on every
    provider, and a person confirms whatever is found.
    """
    folded = unicodedata.normalize("NFKD", company).encode("ascii", "ignore").decode()
    words = re.findall(r"[a-z0-9]+", folded.lower().replace("&", " and "))
    core = [word for word in words if word not in _LEGAL_SUFFIXES] or words
    if not core:
        raise ValidationFailed("a company name needs at least one letter or digit")
    candidates = [
        "".join(core),
        "-".join(core),
        "-".join([*core, "inc"]),
        "".join([*core, "inc"]),
    ]
    if len(core) > 1:
        # "Acme Robotics" is often just "acme".
        candidates.insert(2, core[0])
    seen: list[str] = []
    for candidate in candidates:
        if candidate not in seen and _SLUG.match(candidate):
            seen.append(candidate)
    return seen[:limit]


# --- Records ---------------------------------------------------------------------


class JobBoard(BaseModel):
    """One registered board, as the registry, the CLI and `/v1/boards` show it."""

    model_config = ConfigDict(frozen=True)

    id: int
    provider: BoardProvider
    token: str
    company: str
    enabled: bool
    crawl_interval_seconds: int
    last_crawled_at: datetime | None = None
    last_status: CrawlStatus | None = None
    consecutive_failures: int = 0
    posting_count: int | None = None
    etag: str | None = None
    added_by: str
    terms_acknowledged_by: str | None = None
    terms_acknowledged_at: datetime | None = None
    created_at: datetime
    updated_at: datetime

    @computed_field  # type: ignore[prop-decorator]
    @property
    def url(self) -> str:
        """The board's public page."""
        return board_url(self.provider, self.token)


class JobBoardInput(BaseModel):
    """A board to add. The token is validated against the provider before it is stored."""

    model_config = ConfigDict(extra="forbid")

    provider: BoardProvider
    token: str = Field(min_length=1, max_length=200)
    #: The employer's display name. Empty takes the name the provider reports
    #: (Greenhouse does), else the token.
    company: str | None = Field(default=None, max_length=200)
    crawl_interval_seconds: int = Field(
        default=DEFAULT_CRAWL_INTERVAL_SECONDS,
        ge=MIN_CRAWL_INTERVAL_SECONDS,
        le=MAX_CRAWL_INTERVAL_SECONDS,
    )
    enabled: bool = True
    #: Required for Workday: "I have checked this site's robots.txt and terms."
    acknowledge_terms: bool = False


class BoardCandidate(BaseModel):
    """A board the slug resolver found, for a person to confirm before it is added."""

    provider: BoardProvider
    token: str
    company_name: str | None = None
    posting_count: int | None = None
    url: str
    #: True for Workday: adding it needs `acknowledge_terms`.
    requires_terms_acknowledgement: bool = False
    #: Already in the registry.
    registered: bool = False


@dataclass(frozen=True)
class BoardSeed:
    """One board named in the environment, to be imported once."""

    provider: BoardProvider
    token: str
    company: str


@dataclass(frozen=True)
class SeedReport:
    """What a seed import did."""

    created: tuple[BoardSeed, ...] = ()
    existing: tuple[BoardSeed, ...] = ()
    #: Seeds that were not imported, with why (a malformed token, say).
    skipped: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class BoardProbeResult:
    """What one read of a board's public API showed: it exists, and what it said."""

    company_name: str | None = None
    posting_count: int | None = None


class BoardUnreachable(PersonalOSError):
    """The provider could not be asked whether the board exists: timeout, 5xx, refusal.

    Different from an invalid token, which the provider answered: retrying
    may help, and nothing was stored.
    """

    code = ErrorCode.RETRYABLE
    http_status = 502
    retryable = True
    default_message = "the job board could not be reached"


class BoardProbe(Protocol):
    """Reads a board's public API once to tell whether a token names a board.

    Bound by the composition root to `personalos.providers.board_probe`.
    """

    async def probe(self, provider: BoardProvider, token: str) -> BoardProbeResult | None:
        """The board's details, or `None` if the provider says no such board.

        Raises `BoardUnreachable` when the provider could not be asked.
        """
        ...

    async def resolve(self, company: str) -> list[BoardCandidate]:
        """Every board the providers' public APIs answer for `company`'s candidate slugs."""
        ...


class CrawlRecorder(Protocol):
    """Told how each board answered when an adapter reads it.

    Adapters call it per board during a search; the composition root binds it
    to the registry so `last_crawled_at`, `last_status`,
    `consecutive_failures` and `posting_count` reflect real reads. It must
    not raise: a bookkeeping failure never fails a search.
    """

    def record(
        self,
        provider: str,
        token: str,
        status: CrawlStatus,
        *,
        posting_count: int | None = None,
    ) -> None:
        """Note one read of one board."""
        ...


def env_board_seeds(
    greenhouse: Mapping[str, str],
    lever: Mapping[str, str],
    ashby: Mapping[str, str],
    workday: Mapping[str, str],
) -> tuple[list[BoardSeed], list[tuple[str, str]]]:
    """The boards the environment names, in stored form, and those that are malformed.

    Each malformed one comes back as `(setting entry, reason)` rather than
    failing the import, so one typo does not stop every other board.
    """
    seeds: list[BoardSeed] = []
    skipped: list[tuple[str, str]] = []
    sources: Iterable[tuple[BoardProvider, Mapping[str, str]]] = (
        (BoardProvider.GREENHOUSE, greenhouse),
        (BoardProvider.LEVER, lever),
        (BoardProvider.ASHBY, ashby),
        (BoardProvider.WORKDAY, workday),
    )
    for provider, boards in sources:
        for token, company in boards.items():
            try:
                normalized = normalize_token(provider, token)
            except ValidationFailed as exc:
                skipped.append((f"{SEED_SETTINGS[provider]}[{token!r}]", exc.message))
                continue
            seeds.append(BoardSeed(provider, normalized, (company or "").strip() or normalized))
    return seeds, skipped


__all__ = [
    "BoardCandidate",
    "BoardProbe",
    "BoardProbeResult",
    "BoardProvider",
    "BoardSeed",
    "BoardUnreachable",
    "CrawlRecorder",
    "CrawlStatus",
    "DEFAULT_CRAWL_INTERVAL_SECONDS",
    "JobBoard",
    "JobBoardInput",
    "MAX_CANDIDATE_SLUGS",
    "SEED_ACTOR",
    "SEED_SETTINGS",
    "SeedReport",
    "board_url",
    "candidate_slugs",
    "env_board_seeds",
    "normalize_token",
    "requires_terms_acknowledgement",
    "robots_url",
]
