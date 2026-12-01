"""Backups: what one is called, which ones rotation keeps, and why a restore was refused.

Pure. Writing, encrypting and restoring a backup is
`personalos.persistence.backups`; this module holds the rules that do not need
a database or a file: the name a backup is filed under, the keep-N-daily and
M-weekly rotation, and the errors a backup operation reports.

See docs/BACKUP_AND_RETENTION.md.
"""

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum

from personalos.domain.errors import Conflict, NotFound, ValidationFailed

#: Every backup file is `personalos-<UTC timestamp>.pobak`. The timestamp is
#: the sort key and the rotation's clock, so a file renamed by hand is no
#: longer a backup as far as `list` and rotation are concerned.
BACKUP_PREFIX = "personalos-"
BACKUP_SUFFIX = ".pobak"
_TIMESTAMP_FORMAT = "%Y%m%dT%H%M%S%fZ"
_NAME = re.compile(r"^personalos-(\d{8}T\d{12}Z)\.pobak$")

#: Where the backup encryption key lives in the secret store. A reference, like
#: every other secret's: the key itself is never in the database, a backup, a
#: log or `.env`.
DEFAULT_BACKUP_KEY_REF = "cred://backup/encryption-key"


def backup_file_name(created_at: datetime) -> str:
    """The file name a backup taken at `created_at` (UTC) is written under."""
    return f"{BACKUP_PREFIX}{_as_utc(created_at).strftime(_TIMESTAMP_FORMAT)}{BACKUP_SUFFIX}"


def parse_backup_file_name(name: str) -> datetime | None:
    """When the backup named `name` was taken (naive UTC), or `None` if it is not one."""
    match = _NAME.match(name)
    if match is None:
        return None
    try:
        return datetime.strptime(match.group(1), _TIMESTAMP_FORMAT)
    except ValueError:
        return None


def _as_utc(moment: datetime) -> datetime:
    if moment.tzinfo is None:
        return moment
    return moment.astimezone(timezone.utc).replace(tzinfo=None)


class KeepReason(str, Enum):
    """Why rotation keeps a backup."""

    #: The newest backup. Never rotated away, whatever the settings say.
    LATEST = "latest"
    #: The newest backup of one of the last N days that have one.
    DAILY = "daily"
    #: The newest backup of one of the last M ISO weeks that have one.
    WEEKLY = "weekly"


@dataclass(frozen=True)
class RotationPlan:
    """What rotation keeps, and why, and what it deletes."""

    keep: Mapping[str, tuple[KeepReason, ...]] = field(default_factory=dict)
    delete: tuple[str, ...] = ()


def plan_rotation(
    backups: Mapping[str, datetime], *, keep_daily: int, keep_weekly: int
) -> RotationPlan:
    """Keep the newest backup of each of the last `keep_daily` days and `keep_weekly` weeks.

    Days and weeks are counted among those that have a backup, not on the
    calendar, so a machine that was off for a fortnight does not come back to
    find its last good backup rotated away. The newest backup is always kept.
    Times are UTC; weeks are ISO weeks.
    """
    if keep_daily < 0 or keep_weekly < 0:
        raise ValueError("keep_daily and keep_weekly cannot be negative")
    newest_first = sorted(backups, key=lambda name: (backups[name], name), reverse=True)
    reasons: dict[str, list[KeepReason]] = {}
    if newest_first:
        reasons.setdefault(newest_first[0], []).append(KeepReason.LATEST)

    def keep_newest_per(bucket, limit: int, reason: KeepReason) -> None:
        seen: set = set()
        for name in newest_first:
            key = bucket(backups[name])
            if key in seen:
                continue
            if len(seen) >= limit:
                break
            seen.add(key)
            reasons.setdefault(name, []).append(reason)

    keep_newest_per(lambda moment: moment.date(), keep_daily, KeepReason.DAILY)
    keep_newest_per(lambda moment: moment.isocalendar()[:2], keep_weekly, KeepReason.WEEKLY)
    return RotationPlan(
        keep={name: tuple(reasons[name]) for name in newest_first if name in reasons},
        delete=tuple(name for name in newest_first if name not in reasons),
    )


@dataclass(frozen=True)
class BackupInfo:
    """One backup file, as `backup list` shows it. Read from its unencrypted header."""

    name: str
    path: str
    created_at: datetime
    size_bytes: int
    #: The migration the database was at when it was dumped; a restore
    #: migrates to it first and then to head.
    alembic_revision: str | None
    #: Rows per table at dump time, which a restore is checked against.
    row_counts: Mapping[str, int] = field(default_factory=dict)


class BackupError(ValidationFailed):
    """A backup could not be written, read or restored."""

    default_message = "backup failed"


class BackupKeyMissing(NotFound):
    """No backup encryption key is in the secret store."""

    default_message = (
        "no backup encryption key in the secret store; a restore on a new machine needs "
        "`backup key import` with the key exported from the old one"
    )


class BackupDecryptionFailed(BackupError):
    """The key is wrong, or the file was changed, truncated or is not a backup."""

    default_message = (
        "the backup could not be decrypted: wrong key, or the file is damaged or truncated"
    )


class RestoreTargetNotEmpty(Conflict):
    """A restore was pointed at a database that already holds tables."""

    default_message = "the target database is not empty; pass --replace to overwrite it"


__all__ = [
    "BACKUP_PREFIX",
    "BACKUP_SUFFIX",
    "DEFAULT_BACKUP_KEY_REF",
    "BackupDecryptionFailed",
    "BackupError",
    "BackupInfo",
    "BackupKeyMissing",
    "KeepReason",
    "RestoreTargetNotEmpty",
    "RotationPlan",
    "backup_file_name",
    "parse_backup_file_name",
    "plan_rotation",
]
