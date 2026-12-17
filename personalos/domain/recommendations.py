"""The recommendation ledger: what was recommended, what the user did, what happened.

Pure. `personalos.persistence.recommendations` stores and reads the ledger;
this module is its vocabulary and the arithmetic of the outcome report.

**Three kinds of row, all append-only.**

- A *recommendation*: one verdict this system gave -- apply, maybe or skip on
  a posting (scored at a Job Search run's shortlist), or a follow-up, a reply
  or interview prep it proposed. It carries the score and its components, a
  short reasoning summary, the evidence ids it cites, what was missing, and
  the versions of the scorer, profile and evidence it was made from. It is
  never edited: a correction is a new row naming the one it supersedes.
- A *decision*: what the user did with it -- accepted, rejected, ignored (no
  decision within `DEFAULT_DECISION_WINDOW_DAYS`) or expired (an approval
  nobody answered). A decision on an approval-gated action records the
  approval id and whether the action then actually ran; a recommendation is
  `completed` only once it did.
- An *outcome*: what happened afterwards -- submitted, a recruiter response,
  a screen, an interview, an offer, a rejection, a withdrawal, or no response
  after `DEFAULT_NO_RESPONSE_DAYS`. Taken from application lifecycle
  transitions and classified recruiter mail, or entered by hand for what
  happened off-system.

**The report never shows a rate without its count.** Every `Rate` carries its
numerator and denominator; below the minimum sample size its value is `None`
and its label says "not enough data", and above it the value comes with a 95%
Wilson interval, so two of three reads as "2/3, interval 21%-94%" and not as
67%.

**Nothing here tunes anything.** `calibration_hints` can say that a band
looks miscalibrated (MAYBE answered more often than APPLY, with intervals
that do not overlap); changing a weight or a threshold is a new scorer
version, run through the eval harness. Each ledger row keeps the scorer
version it was made with.

**What is stored is short and structured.** Ids, enums, numbers and a
reasoning summary composed by this system, cut to `MAX_REASONING_CHARS` and
redacted. Never an email body, a resume or a posting description; a missing
requirement is a short phrase cut to `MAX_REQUIREMENT_CHARS`, and posting
text is treated as data, never as an instruction.
"""

import hashlib
import math
import statistics
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from personalos.domain.job_search import Recommendation
from personalos.domain.models import ApplicationStatus, CommunicationEventClassification
from personalos.domain.redaction import redact_text

#: Days a recommendation may go without a decision before the ledger's sweep
#: records it as ignored.
DEFAULT_DECISION_WINDOW_DAYS = 14
#: Days after submission without any recruiter response before the sweep
#: records `no_response`.
DEFAULT_NO_RESPONSE_DAYS = 21
#: Below this many submitted recommendations a rate is "not enough data".
DEFAULT_MIN_SAMPLE_SIZE = 5
#: z for the 95% Wilson interval.
WILSON_Z = 1.96

#: Longest reasoning summary stored.
MAX_REASONING_CHARS = 500
#: Longest missing-requirement phrase stored, and how many are kept.
MAX_REQUIREMENT_CHARS = 120
MAX_REQUIREMENTS = 20
#: How many cited evidence ids are kept.
MAX_EVIDENCE_IDS = 50
#: Longest note on a manual decision, outcome or correction.
MAX_NOTE_CHARS = 280

#: `decided_by` / `recorded_by` of rows the ledger's own sweep writes.
LEDGER_SWEEP_ACTOR = "system:recommendation_ledger"
#: `recorded_by` of outcomes taken from lifecycle transitions and recruiter mail.
LEDGER_AUTOMATIC_ACTOR = "system:outcome_capture"

#: Width of a score band (`score_band`).
SCORE_BAND_WIDTH = 0.2
#: A score component at or above this is "high" in the by-component split.
COMPONENT_HIGH_THRESHOLD = 0.5

#: Page size of the timeline listing when the caller names none, and the most one page holds.
DEFAULT_TIMELINE_PAGE_SIZE = 50
MAX_TIMELINE_PAGE_SIZE = 200


class RecommendationKind(str, Enum):
    """What was recommended."""

    APPLY = "apply"
    MAYBE = "maybe"
    SKIP = "skip"
    FOLLOW_UP = "follow_up"
    REPLY = "reply"
    PREP = "prep"


#: Kinds that are a verdict on a posting, and so have a band and a score.
POSTING_KINDS: frozenset[RecommendationKind] = frozenset(
    {RecommendationKind.APPLY, RecommendationKind.MAYBE, RecommendationKind.SKIP}
)

_KIND_BY_BAND = {
    Recommendation.APPLY: RecommendationKind.APPLY,
    Recommendation.MAYBE: RecommendationKind.MAYBE,
    Recommendation.SKIP: RecommendationKind.SKIP,
}


def kind_for_band(band: Recommendation) -> RecommendationKind:
    """The posting kind a scorer's verdict is recorded as."""
    return _KIND_BY_BAND[band]


class DecisionKind(str, Enum):
    """What the user did with a recommendation."""

    ACCEPTED = "accepted"
    REJECTED = "rejected"
    #: No decision within the window (`DEFAULT_DECISION_WINDOW_DAYS`).
    IGNORED = "ignored"
    #: An approval for the recommended action expired unanswered.
    EXPIRED = "expired"


#: Decisions a person can record by hand. Ignored and expired are the system's to record.
MANUAL_DECISIONS: frozenset[DecisionKind] = frozenset(
    {DecisionKind.ACCEPTED, DecisionKind.REJECTED}
)


class OutcomeKind(str, Enum):
    """What happened after a recommendation."""

    APPLICATION_SUBMITTED = "application_submitted"
    RECRUITER_RESPONSE = "recruiter_response"
    SCREEN = "screen"
    INTERVIEW = "interview"
    OFFER = "offer"
    REJECTED = "rejected"
    WITHDRAWN = "withdrawn"
    NO_RESPONSE = "no_response"


#: Outcomes that mean the employer answered: the numerator of the response rate.
RESPONSE_OUTCOMES: frozenset[OutcomeKind] = frozenset(
    {
        OutcomeKind.RECRUITER_RESPONSE,
        OutcomeKind.SCREEN,
        OutcomeKind.INTERVIEW,
        OutcomeKind.OFFER,
        OutcomeKind.REJECTED,
    }
)
#: Outcomes that count towards the interview rate. A screen is a response, not an interview.
INTERVIEW_OUTCOMES: frozenset[OutcomeKind] = frozenset({OutcomeKind.INTERVIEW, OutcomeKind.OFFER})
#: Outcomes that imply the application went in, even with no `application_submitted` on file.
SUBMITTED_OUTCOMES: frozenset[OutcomeKind] = RESPONSE_OUTCOMES | {
    OutcomeKind.APPLICATION_SUBMITTED,
    OutcomeKind.NO_RESPONSE,
}


class OutcomeSource(str, Enum):
    """Where an outcome came from."""

    #: An application lifecycle transition (`event_log`).
    LIFECYCLE = "lifecycle"
    #: A classified recruiter message (`communication_events`).
    RECRUITER_EVENT = "recruiter_event"
    #: The ledger's own sweep (`no_response`).
    SWEEP = "sweep"
    #: Entered by a person through the CLI or the UI.
    MANUAL = "manual"


class RecommendationStatus(str, Enum):
    """Where a recommendation stands, derived from its decisions and outcomes."""

    OPEN = "open"
    #: Accepted, but nothing has run yet. Not completed.
    ACCEPTED = "accepted"
    #: Accepted and the action ran (or the application went in).
    COMPLETED = "completed"
    REJECTED = "rejected"
    IGNORED = "ignored"
    EXPIRED = "expired"


_OUTCOME_BY_STATUS: Mapping[ApplicationStatus, OutcomeKind] = {
    ApplicationStatus.APPLIED: OutcomeKind.APPLICATION_SUBMITTED,
    ApplicationStatus.RESPONSE: OutcomeKind.RECRUITER_RESPONSE,
    ApplicationStatus.INTERVIEWING: OutcomeKind.INTERVIEW,
    ApplicationStatus.OFFER: OutcomeKind.OFFER,
    ApplicationStatus.REJECTED: OutcomeKind.REJECTED,
    ApplicationStatus.WITHDRAWN: OutcomeKind.WITHDRAWN,
}

_OUTCOME_BY_CLASSIFICATION: Mapping[CommunicationEventClassification, OutcomeKind] = {
    CommunicationEventClassification.RECRUITER_RESPONSE: OutcomeKind.RECRUITER_RESPONSE,
    CommunicationEventClassification.ACTION_REQUIRED: OutcomeKind.RECRUITER_RESPONSE,
    CommunicationEventClassification.INTERVIEW_INVITE: OutcomeKind.INTERVIEW,
    CommunicationEventClassification.REJECTION: OutcomeKind.REJECTED,
    CommunicationEventClassification.OFFER: OutcomeKind.OFFER,
}


def outcome_for_status(status: ApplicationStatus) -> OutcomeKind | None:
    """The outcome an application reaching `status` records, if any.

    Statuses that are the user's own bookkeeping (saved, preparing, stalled,
    follow-up pending, ...) record nothing.
    """
    return _OUTCOME_BY_STATUS.get(status)


def outcome_for_classification(
    classification: CommunicationEventClassification,
) -> OutcomeKind | None:
    """The outcome a classified recruiter message records, if any.

    A general update ("we received your application") and unrelated mail
    record nothing: neither is the employer answering.
    """
    return _OUTCOME_BY_CLASSIFICATION.get(classification)


def score_band(score: float | None) -> str | None:
    """The `SCORE_BAND_WIDTH`-wide band a score falls in, as `"0.6-0.8"`. 1.0 is in the top band."""
    if score is None:
        return None
    bands = round(1 / SCORE_BAND_WIDTH)
    index = min(max(int(math.floor(score / SCORE_BAND_WIDTH + 1e-9)), 0), bands - 1)
    low = index * SCORE_BAND_WIDTH
    return f"{low:.1f}-{low + SCORE_BAND_WIDTH:.1f}"


def ledger_dedupe_key(
    *,
    user_id: UUID,
    kind: RecommendationKind,
    subject_key: str,
    scorer_version: str | None,
    profile_version: int | None,
    evidence_version: str | None,
) -> str:
    """The identity of a recommendation: who, what, about which subject, from which inputs.

    The same verdict on the same subject from the same inputs is the same
    recommendation, whichever run or retry made it -- so re-running a
    workflow step, or the next day's run with nothing changed, writes no
    second row. A new profile, new evidence or a new scorer is a new one.
    """
    parts = (
        str(user_id).lower(),
        kind.value,
        subject_key,
        scorer_version or "",
        "" if profile_version is None else str(profile_version),
        evidence_version or "",
    )
    return hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()


def clean_text(text: str | None, limit: int) -> str | None:
    """`text` redacted, whitespace-collapsed and cut to `limit` characters."""
    if text is None:
        return None
    cleaned = " ".join(redact_text(str(text)).split())
    if len(cleaned) > limit:
        cleaned = cleaned[: limit - 1].rstrip() + "…"
    return cleaned or None


def clean_requirements(requirements: Iterable[str]) -> tuple[str, ...]:
    """Missing requirements as stored: short phrases, redacted, at most `MAX_REQUIREMENTS`."""
    kept: list[str] = []
    for requirement in requirements:
        phrase = clean_text(requirement, MAX_REQUIREMENT_CHARS)
        if phrase and phrase not in kept:
            kept.append(phrase)
        if len(kept) >= MAX_REQUIREMENTS:
            break
    return tuple(kept)


def clean_evidence_ids(ids: Iterable[str]) -> tuple[str, ...]:
    """Cited evidence ids, de-duplicated in order, at most `MAX_EVIDENCE_IDS`."""
    kept: list[str] = []
    for value in ids:
        text = str(value).strip()[:100]
        if text and text not in kept:
            kept.append(text)
        if len(kept) >= MAX_EVIDENCE_IDS:
            break
    return tuple(kept)


# --- What the graph hands the ledger ----------------------------------------------------


class _Value(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class RecommendationDraft(_Value):
    """One recommendation as a Job Search node made it, before it is stored.

    `evidence_version` may be left out: the graph cannot read the evidence
    store, so the ledger fills it in from what is on file when it records.
    `posting_key` lets the ledger resolve `job_posting_id` when the run did
    not store the posting itself.
    """

    user_id: UUID
    actor_id: str | None = None
    workflow_id: UUID | None = None
    kind: RecommendationKind
    #: What it is about: a posting's content key, or the proposed action's idempotency key.
    subject_key: str = Field(min_length=1, max_length=255)
    job_posting_id: UUID | None = None
    posting_key: str | None = None
    application_id: UUID | None = None
    action_id: UUID | None = None
    band: Recommendation | None = None
    score: float | None = None
    components: dict[str, float] = Field(default_factory=dict)
    reasoning_summary: str | None = None
    evidence_ids: tuple[str, ...] = ()
    missing_requirements: tuple[str, ...] = ()
    scorer_version: str | None = None
    profile_version: int | None = None
    evidence_version: str | None = None
    model: str | None = None
    provider: str | None = None
    board: str | None = None
    source: str | None = None
    company: str | None = None


class ActionDecision(_Value):
    """What became of one approval-gated action a recommendation proposed.

    Built by `execute_approved_actions` once the approval was answered.
    `executed` is True only when the action actually ran and succeeded.
    """

    user_id: UUID
    action_id: UUID
    #: The kind of recommendation the action carried out.
    kind: RecommendationKind
    decision: DecisionKind
    approval_id: UUID | None = None
    executed: bool = False
    decided_by: str | None = None
    decided_at: datetime | None = None
    #: For a submission: the posting's content key, which names the recommendation.
    subject_key: str | None = None
    application_id: UUID | None = None


# --- What the ledger reads back ----------------------------------------------------------


class DecisionEntry(_Value):
    """One recorded decision."""

    decision_id: UUID
    decision: DecisionKind
    approval_id: UUID | None = None
    #: The approval-gated action decided on. A reference, not an action
    #: listing: the action and its status are the workflow's to show.
    action_ref: UUID | None = None
    executed: bool = False
    decided_by: str | None = None
    note: str | None = None
    decided_at: datetime


class OutcomeEntry(_Value):
    """One recorded outcome."""

    outcome_id: UUID
    outcome: OutcomeKind
    source: OutcomeSource
    application_id: UUID | None = None
    note: str | None = None
    recorded_by: str | None = None
    occurred_at: datetime


class LedgerEntry(_Value):
    """One recommendation as stored, without what followed it."""

    recommendation_id: UUID
    kind: RecommendationKind
    band: Recommendation | None = None
    score: float | None = None
    score_band: str | None = None
    components: dict[str, float] = Field(default_factory=dict)
    reasoning_summary: str | None = None
    evidence_ids: tuple[str, ...] = ()
    missing_requirements: tuple[str, ...] = ()
    workflow_id: UUID | None = None
    job_posting_id: UUID | None = None
    application_id: UUID | None = None
    #: The action it proposed, when it proposed one (a reference; see `DecisionEntry`).
    action_ref: UUID | None = None
    scorer_version: str | None = None
    profile_version: int | None = None
    evidence_version: str | None = None
    model: str | None = None
    provider: str | None = None
    board: str | None = None
    source: str | None = None
    company: str | None = None
    #: The recommendation this one corrects, when it is a correction.
    supersedes_id: UUID | None = None
    correction_note: str | None = None
    created_at: datetime


class RecommendationTimeline(_Value):
    """A recommendation with everything that followed it, oldest first.

    `decisions` and `outcomes` include those recorded against any
    recommendation this one corrects. `superseded_by` is set on a row a
    later correction replaced; the report counts only the latest.
    """

    recommendation: LedgerEntry
    status: RecommendationStatus
    decisions: tuple[DecisionEntry, ...] = ()
    outcomes: tuple[OutcomeEntry, ...] = ()
    superseded_by: UUID | None = None


class TimelinePage(_Value):
    """One page of recommendations, newest first."""

    timelines: list[RecommendationTimeline]
    total: int
    limit: int
    offset: int
    next_offset: int | None = None


def status_of(
    decisions: Sequence[DecisionEntry], outcomes: Sequence[OutcomeEntry]
) -> RecommendationStatus:
    """Where a recommendation stands. Completed only when something actually ran.

    The latest decision counts. Accepted becomes completed when its action
    ran (`executed`) or when the application went in -- a submitted outcome
    is something having happened, not something approved.
    """
    submitted = any(item.outcome in SUBMITTED_OUTCOMES for item in outcomes)
    if not decisions:
        return RecommendationStatus.COMPLETED if submitted else RecommendationStatus.OPEN
    latest = max(decisions, key=lambda item: item.decided_at)
    if latest.decision is DecisionKind.ACCEPTED:
        executed = any(
            item.decision is DecisionKind.ACCEPTED and item.executed for item in decisions
        )
        return (
            RecommendationStatus.COMPLETED
            if executed or submitted
            else RecommendationStatus.ACCEPTED
        )
    return RecommendationStatus(latest.decision.value)


# --- The report ---------------------------------------------------------------------------


class OutcomeQuery(_Value):
    """Which recommendations a report or listing covers."""

    #: Made at or after / before this time.
    since: datetime | None = None
    until: datetime | None = None
    kinds: tuple[RecommendationKind, ...] = ()
    bands: tuple[Recommendation, ...] = ()
    #: A board token or a provider (`greenhouse`, ...): matches either.
    board: str | None = None
    company: str | None = None
    #: `score_band` values, as `"0.6-0.8"`.
    score_bands: tuple[str, ...] = ()
    limit: int = Field(default=DEFAULT_TIMELINE_PAGE_SIZE, ge=1, le=MAX_TIMELINE_PAGE_SIZE)
    offset: int = Field(default=0, ge=0)


class Rate(_Value):
    """A rate that is never shown without its count.

    `value` is `None` below the minimum sample size, and `label` then says
    "not enough data"; `low` and `high` are the 95% Wilson interval.
    """

    count: int
    total: int
    value: float | None = None
    low: float | None = None
    high: float | None = None
    enough_data: bool
    label: str


def wilson_interval(count: int, total: int, z: float = WILSON_Z) -> tuple[float, float] | None:
    """The Wilson score interval for `count` successes in `total` trials, or `None` for none."""
    if total <= 0:
        return None
    p = count / total
    denominator = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    margin = (z / denominator) * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total))
    return max(0.0, centre - margin), min(1.0, centre + margin)


def rate(count: int, total: int, *, min_sample: int = DEFAULT_MIN_SAMPLE_SIZE) -> Rate:
    """`count` of `total`, with its interval -- or "not enough data" below `min_sample`."""
    if count < 0 or total < 0 or count > total:
        raise ValueError(f"not a rate: {count} of {total}")
    raw = f"{count}/{total}"
    if total < max(min_sample, 1):
        return Rate(count=count, total=total, enough_data=False, label=f"{raw} (not enough data)")
    low, high = wilson_interval(count, total) or (0.0, 0.0)
    value = count / total
    return Rate(
        count=count,
        total=total,
        value=value,
        low=low,
        high=high,
        enough_data=True,
        label=f"{raw} = {value:.0%} (95% CI {low:.0%}-{high:.0%})",
    )


class GroupSummary(_Value):
    """The counts and rates of one group of recommendations."""

    group: str
    #: Recommendations in the group.
    recommendations: int
    #: Of them, how many the user accepted, rejected, ignored or let expire.
    decisions: dict[str, int] = Field(default_factory=dict)
    #: Of them, how many went in as applications: the base of both rates.
    submitted: int
    responded: int
    interviewed: int
    response_rate: Rate
    interview_rate: Rate
    #: Median days from submission to the first response, over those that had one.
    median_days_to_first_response: float | None = None
    #: How many responses the median is over.
    responses_timed: int = 0


class OutcomeSummary(_Value):
    """The outcome report: counts and rates, overall and by group, each with its sample size."""

    generated_at: datetime
    min_sample_size: int
    total: GroupSummary
    by_band: list[GroupSummary]
    by_kind: list[GroupSummary]
    by_board: list[GroupSummary]
    by_score_band: list[GroupSummary]
    #: Per score component: `"<component>: high"` (at or above
    #: `COMPONENT_HIGH_THRESHOLD`) and `"<component>: low"`.
    by_component: list[GroupSummary]
    #: Suggestions only. Nothing changes scoring on its own.
    hints: list[str] = Field(default_factory=list)


@dataclass(frozen=True)
class ReportRow:
    """One recommendation (the latest of its correction chain) with what followed it."""

    entry: LedgerEntry
    decisions: tuple[DecisionEntry, ...] = ()
    outcomes: tuple[OutcomeEntry, ...] = ()

    @property
    def submitted_at(self) -> datetime | None:
        """When the application went in, if it did."""
        times = [item.occurred_at for item in self.outcomes if item.outcome in SUBMITTED_OUTCOMES]
        explicit = [
            item.occurred_at
            for item in self.outcomes
            if item.outcome is OutcomeKind.APPLICATION_SUBMITTED
        ]
        if explicit:
            return min(explicit)
        return min(times) if times else None

    @property
    def submitted(self) -> bool:
        return self.submitted_at is not None

    @property
    def first_response_at(self) -> datetime | None:
        times = [item.occurred_at for item in self.outcomes if item.outcome in RESPONSE_OUTCOMES]
        return min(times) if times else None

    @property
    def interviewed(self) -> bool:
        return any(item.outcome in INTERVIEW_OUTCOMES for item in self.outcomes)

    @property
    def latest_decision(self) -> DecisionKind | None:
        if not self.decisions:
            return None
        return max(self.decisions, key=lambda item: item.decided_at).decision


@dataclass
class _Tally:
    recommendations: int = 0
    decisions: dict[str, int] = field(default_factory=dict)
    submitted: int = 0
    responded: int = 0
    interviewed: int = 0
    days_to_response: list[float] = field(default_factory=list)

    def add(self, row: ReportRow) -> None:
        self.recommendations += 1
        decision = row.latest_decision
        if decision is not None:
            self.decisions[decision.value] = self.decisions.get(decision.value, 0) + 1
        submitted_at = row.submitted_at
        if submitted_at is None:
            return
        self.submitted += 1
        first = row.first_response_at
        if first is not None:
            self.responded += 1
            self.days_to_response.append(max((first - submitted_at).total_seconds(), 0) / 86400)
        if row.interviewed:
            self.interviewed += 1

    def summary(self, group: str, min_sample: int) -> GroupSummary:
        return GroupSummary(
            group=group,
            recommendations=self.recommendations,
            decisions=dict(sorted(self.decisions.items())),
            submitted=self.submitted,
            responded=self.responded,
            interviewed=self.interviewed,
            response_rate=rate(self.responded, self.submitted, min_sample=min_sample),
            interview_rate=rate(self.interviewed, self.submitted, min_sample=min_sample),
            median_days_to_first_response=(
                round(statistics.median(self.days_to_response), 2)
                if self.days_to_response
                else None
            ),
            responses_timed=len(self.days_to_response),
        )


def _grouped(
    rows: Iterable[ReportRow], keys, min_sample: int, order: Sequence[str] = ()
) -> list[GroupSummary]:
    tallies: dict[str, _Tally] = {}
    for row in rows:
        for key in keys(row):
            tallies.setdefault(key, _Tally()).add(row)
    rank = {name: index for index, name in enumerate(order)}
    names = sorted(tallies, key=lambda name: (rank.get(name, len(rank)), name))
    return [tallies[name].summary(name, min_sample) for name in names]


_BAND_ORDER = [band.value for band in Recommendation] + ["none"]
_KIND_ORDER = [kind.value for kind in RecommendationKind]


def summarize(
    rows: Sequence[ReportRow],
    *,
    min_sample: int = DEFAULT_MIN_SAMPLE_SIZE,
    now: datetime | None = None,
) -> OutcomeSummary:
    """The outcome report over `rows`: every rate beside its count."""
    total = _Tally()
    for row in rows:
        total.add(row)

    def components(row: ReportRow) -> list[str]:
        return [
            f"{name}: {'high' if value >= COMPONENT_HIGH_THRESHOLD else 'low'}"
            for name, value in sorted(row.entry.components.items())
        ]

    by_band = _grouped(
        rows,
        lambda row: [row.entry.band.value if row.entry.band else "none"],
        min_sample,
        _BAND_ORDER,
    )
    summary = OutcomeSummary(
        generated_at=now or datetime.utcnow(),
        min_sample_size=min_sample,
        total=total.summary("all", min_sample),
        by_band=by_band,
        by_kind=_grouped(rows, lambda row: [row.entry.kind.value], min_sample, _KIND_ORDER),
        by_board=_grouped(
            rows,
            lambda row: [row.entry.board or row.entry.source or "unknown"],
            min_sample,
        ),
        by_score_band=_grouped(
            rows,
            lambda row: [row.entry.score_band] if row.entry.score_band else [],
            min_sample,
        ),
        by_component=_grouped(rows, components, min_sample),
    )
    return summary.model_copy(update={"hints": calibration_hints(summary)})


def calibration_hints(summary: OutcomeSummary) -> list[str]:
    """Where the outcomes suggest a band is miscalibrated. Suggestions only.

    Said only when both groups have enough data and their 95% intervals do
    not overlap -- a lower band doing better than a higher one by more than
    chance. Acting on one is a new scorer version through the eval harness.
    """
    bands = {group.group: group for group in summary.by_band}
    hints: list[str] = []
    for better, worse in (("APPLY", "MAYBE"), ("APPLY", "SKIP"), ("MAYBE", "SKIP")):
        high, low = bands.get(better), bands.get(worse)
        if high is None or low is None:
            continue
        for metric in ("response_rate", "interview_rate"):
            above: Rate = getattr(low, metric)
            below: Rate = getattr(high, metric)
            if not (above.enough_data and below.enough_data):
                continue
            if above.low is not None and below.high is not None and above.low > below.high:
                hints.append(
                    f"{worse} recommendations have a higher {metric.replace('_', ' ')} than "
                    f"{better} ({above.label} vs {below.label}); the {better}/{worse} threshold "
                    "may be miscalibrated. Change it through a new scorer version and the eval "
                    "harness, not here."
                )
    return hints


__all__ = [
    "ActionDecision",
    "COMPONENT_HIGH_THRESHOLD",
    "DEFAULT_DECISION_WINDOW_DAYS",
    "DEFAULT_MIN_SAMPLE_SIZE",
    "DEFAULT_NO_RESPONSE_DAYS",
    "DEFAULT_TIMELINE_PAGE_SIZE",
    "DecisionEntry",
    "DecisionKind",
    "GroupSummary",
    "INTERVIEW_OUTCOMES",
    "LEDGER_AUTOMATIC_ACTOR",
    "LEDGER_SWEEP_ACTOR",
    "LedgerEntry",
    "MANUAL_DECISIONS",
    "MAX_NOTE_CHARS",
    "MAX_REASONING_CHARS",
    "MAX_TIMELINE_PAGE_SIZE",
    "OutcomeEntry",
    "OutcomeKind",
    "OutcomeQuery",
    "OutcomeSource",
    "OutcomeSummary",
    "POSTING_KINDS",
    "RESPONSE_OUTCOMES",
    "Rate",
    "RecommendationDraft",
    "RecommendationKind",
    "RecommendationStatus",
    "RecommendationTimeline",
    "ReportRow",
    "SUBMITTED_OUTCOMES",
    "TimelinePage",
    "calibration_hints",
    "clean_evidence_ids",
    "clean_requirements",
    "clean_text",
    "kind_for_band",
    "ledger_dedupe_key",
    "outcome_for_classification",
    "outcome_for_status",
    "rate",
    "score_band",
    "status_of",
    "summarize",
    "wilson_interval",
]
