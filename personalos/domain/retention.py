"""Data retention and deliberate purges: what may be removed, and after how long.

Pure. `personalos.persistence.retention` applies a `RetentionPolicy` and
`personalos.persistence.purge` carries out a purge; this module is the
vocabulary they share and the rules that need no database.

Retention removes data that has done its job: events already delivered,
progress events of finished workflows, the checkpoint history behind a
finished run, email text past the point it is useful, superseded drafts no
action depended on, evidence nothing cites any more, and job postings long
closed that no application points to. It never removes the
audit trail (`PROTECTED_TABLES`) and never removes evidence a retained artifact
version still cites.

A purge is the user deleting their own data on purpose. It is recorded in the
audit trail as having happened -- its scope, who ran it, when -- and never with
what it removed.

See docs/BACKUP_AND_RETENTION.md.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum


class RetentionClass(str, Enum):
    """One kind of data with its own retention period."""

    #: Outbox rows already delivered, and the consumer inbox rows
    #: (`consumed_events`) whose event is no longer in the outbox.
    PROCESSED_EVENTS = "processed_events"
    #: Progress events of workflows with nothing running, and the superseded
    #: checkpoint history of completed runs.
    WORKFLOW_HISTORY = "workflow_history"
    #: Dead-lettered and quarantined outbox rows, and the superseded checkpoint
    #: history of failed and cancelled runs.
    FAILED_PAYLOADS = "failed_payloads"
    #: Subject, sender and summary stored with a recruiter message, and its
    #: embedding. The message id stays, so the message can be fetched again.
    EMAIL_CONTENT = "email_content"
    #: Superseded resume and cover-letter versions no action depended on.
    DRAFTS = "drafts"
    #: Evidence chunks a newer resume no longer contains, once nothing cites them.
    RETIRED_EVIDENCE = "retired_evidence"
    #: Job postings closed this long ago (`job_postings.closed_at`) that no
    #: application references, and their embeddings. A posting an
    #: application points to is never removed.
    CLOSED_POSTINGS = "closed_postings"
    #: The recommendation ledger: a recommendation, its corrections, decisions
    #: and outcomes, removed together once the newest row of the chain is
    #: older than the period.
    RECOMMENDATIONS = "recommendations"


#: Days each class is kept. 0 keeps it forever.
DEFAULT_RETENTION_DAYS: Mapping[RetentionClass, int] = {
    # Longer than GMAIL_BACKFILL_DAYS (14), so a mailbox resync re-reading
    # recent mail still finds the inbox rows that make it a no-op.
    RetentionClass.PROCESSED_EVENTS: 30,
    RetentionClass.WORKFLOW_HISTORY: 90,
    RetentionClass.FAILED_PAYLOADS: 90,
    RetentionClass.EMAIL_CONTENT: 30,
    RetentionClass.DRAFTS: 180,
    RetentionClass.RETIRED_EVIDENCE: 30,
    RetentionClass.CLOSED_POSTINGS: 30,
    # Two years: the report needs history to say anything, and a ledger row is
    # ids and numbers, not content.
    RetentionClass.RECOMMENDATIONS: 730,
}

#: The order classes are applied in. Drafts go before retired evidence, so
#: evidence that only a removed draft cited is removable in the same pass.
RETENTION_ORDER: tuple[RetentionClass, ...] = (
    RetentionClass.PROCESSED_EVENTS,
    RetentionClass.WORKFLOW_HISTORY,
    RetentionClass.FAILED_PAYLOADS,
    RetentionClass.EMAIL_CONTENT,
    RetentionClass.DRAFTS,
    RetentionClass.RETIRED_EVIDENCE,
    RetentionClass.CLOSED_POSTINGS,
    RetentionClass.RECOMMENDATIONS,
)

#: The audit trail. Retention never deletes from these tables; only a purge
#: of everything does, and it then records that it did.
PROTECTED_TABLES: frozenset[str] = frozenset(
    {"audit_events", "policy_decisions", "approvals", "tool_executions"}
)

#: `communication_events.metadata_json` keys that hold message text, removed
#: by `EMAIL_CONTENT` retention. Ids, classification and confidences stay.
EMAIL_CONTENT_KEYS: tuple[str, ...] = ("subject", "from_address", "summary")
#: Set in the metadata of a message whose text was removed, to when it was.
EMAIL_CONTENT_REMOVED_KEY = "content_removed_at"

#: Artifact types `DRAFTS` retention may remove. A recruiter reply is mail
#: that may have been sent, and every version is a different reply rather
#: than a revision of one, so replies are kept (a purge of email removes them).
PRUNABLE_ARTIFACT_TYPES: frozenset[str] = frozenset({"resume", "cover_letter"})

#: How many of a finished thread's newest checkpoints, per namespace, are
#: kept when its older history is removed: the one every reader resumes or
#: reports from, and its parent.
KEPT_CHECKPOINTS_PER_THREAD = 2


@dataclass(frozen=True)
class RetentionPolicy:
    """Days to keep each `RetentionClass`. 0 (or a missing class) keeps it forever."""

    days: Mapping[RetentionClass, int] = field(default_factory=lambda: dict(DEFAULT_RETENTION_DAYS))

    def __post_init__(self) -> None:
        for retention_class, days in self.days.items():
            if days < 0:
                raise ValueError(f"retention for {retention_class.value} cannot be negative")

    def cutoff(self, retention_class: RetentionClass, now: datetime) -> datetime | None:
        """Rows of the class older than this are expired; `None` keeps them all."""
        days = self.days.get(retention_class, 0)
        if days <= 0:
            return None
        return now - timedelta(days=days)


@dataclass
class RetentionReport:
    """What one retention pass removed (or, in a dry run, would remove), per class and table."""

    dry_run: bool = False
    removed: dict[RetentionClass, dict[str, int]] = field(default_factory=dict)

    def record(self, retention_class: RetentionClass, table: str, count: int) -> None:
        """Add `count` rows of `table` to the class's tally."""
        tally = self.removed.setdefault(retention_class, {})
        tally[table] = tally.get(table, 0) + count

    @property
    def total(self) -> int:
        """Rows removed (or changed, for email content) across every class."""
        return sum(count for tables in self.removed.values() for count in tables.values())

    def as_dict(self) -> dict:
        """The report as plain JSON-able data, for the log line and the CLI."""
        return {
            "dry_run": self.dry_run,
            "total": self.total,
            "removed": {
                retention_class.value: dict(sorted(tables.items()))
                for retention_class, tables in self.removed.items()
            },
        }


class PurgeScope(str, Enum):
    """What a purge deletes."""

    #: One application and everything derived from it.
    APPLICATION = "application"
    #: Everything read out of or written for email: recruiter messages, their
    #: commitments and embeddings, reply drafts, and the inbox's events.
    EMAIL = "email"
    #: The recommendation ledger: every recommendation, decision and outcome.
    OUTCOMES = "outcomes"
    #: Everything, the audit trail included. Connection references
    #: (`credentials`) stay; `auth google --revoke` removes them.
    ALL = "all"


#: `audit_events.action` of the entry a purge leaves.
PURGE_AUDIT_ACTION = "data.purged"


def purge_audit_target(scope: PurgeScope) -> str:
    """`audit_events.target_ref` of a purge: its scope, and nothing it removed."""
    return f"purge:{scope.value}"


@dataclass
class PurgeReport:
    """Rows a purge removed (or, previewed, would remove), per table."""

    scope: PurgeScope
    dry_run: bool = False
    removed: dict[str, int] = field(default_factory=dict)

    def record(self, table: str, count: int) -> None:
        """Add `count` rows of `table`."""
        if count:
            self.removed[table] = self.removed.get(table, 0) + count

    @property
    def total(self) -> int:
        """Rows removed across every table."""
        return sum(self.removed.values())

    def as_dict(self) -> dict:
        """The report as plain JSON-able data."""
        return {
            "scope": self.scope.value,
            "dry_run": self.dry_run,
            "total": self.total,
            "removed": dict(sorted(self.removed.items())),
        }


__all__ = [
    "DEFAULT_RETENTION_DAYS",
    "EMAIL_CONTENT_KEYS",
    "EMAIL_CONTENT_REMOVED_KEY",
    "KEPT_CHECKPOINTS_PER_THREAD",
    "PROTECTED_TABLES",
    "PRUNABLE_ARTIFACT_TYPES",
    "PURGE_AUDIT_ACTION",
    "PurgeReport",
    "PurgeScope",
    "RETENTION_ORDER",
    "RetentionClass",
    "RetentionPolicy",
    "RetentionReport",
    "purge_audit_target",
]
