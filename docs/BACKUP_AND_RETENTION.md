# Backups, restore and data retention

Everything PersonalOS knows is in one PostgreSQL database: applications,
evidence, drafts, approvals, the audit trail, the event log. This page covers
how that database is backed up, how to restore it, how much you can lose, how
old data is removed, and how to delete your data on purpose.

- [In short](#in-short)
- [Backups](#backups)
- [The backup key](#the-backup-key)
- [Restoring](#restoring)
- [Recovery objectives](#recovery-objectives)
- [Retention](#retention)
- [Traces and logs](#traces-and-logs)
- [Purging your data](#purging-your-data)
- [What is tested](#what-is-tested)

## In short

```bash
python -m personalos.cli backup create          # back up now
python -m personalos.cli backup list            # what there is, and what rotation keeps
python -m personalos.cli backup verify latest   # decrypt it, count rows, scan for secrets
python -m personalos.cli backup key export      # copy the key somewhere safe, off this machine
python -m personalos.cli backup restore latest --database-url postgresql://.../scratch
python -m personalos.cli retention run --dry-run
python -m personalos.cli purge application <id>
```

In the compose stack, run the same commands with
`docker compose exec worker python -m personalos.cli ...`. The worker there
takes a backup every day on its own.

**Do these two things once:** export the backup key and store it in a
password manager, and make sure the backup directory is copied somewhere other
than this disk. A backup on the same disk as the database does not survive
that disk failing, and a backup without its key cannot be read.

## Backups

**What is backed up.** Every row of every table, taken in one consistent
snapshot (a `REPEATABLE READ` transaction, the same guarantee `pg_dump`
gives). The schema is not copied. Each backup records which migration the
database was at, and a restore rebuilds the schema by running the migrations.

**What is not backed up.** Secrets. Refresh tokens, API keys, the OAuth
client secret and the API token are in the OS keychain (or, in containers,
the secret files volume), never in the database. The database and the backups
hold only `cred://` references to them. `backup create` and `backup verify`
scan every row with the same patterns the log redactor uses, and report any
row that looks like a credential by table and row number (never the value).

**Where.** `BACKUP_DIR`, which defaults to `~/.local/share/personalos/backups`
(`$XDG_DATA_HOME/personalos/backups`). A directory inside the repository is
refused, so a backup cannot be committed or copied into an image. Files are
`personalos-<UTC time>.pobak`, mode `0600`, in a `0700` directory. In the
compose stack they go to the `personalos-backups` volume, or to a host
directory if you set `PERSONALOS_BACKUP_DIR` (it must be writable by uid 10001).

**Encryption.** AES-256-GCM, in 1 MiB chunks after gzip compression. The
header (format, time, migration revision) is unencrypted so `backup list`
works without the key, but it is authenticated: editing it, reordering chunks
or cutting the file short makes the whole backup fail to decrypt rather than
restore partially. A backup is written as `*.partial`, read back and decrypted
in full, and only then renamed, so a listed backup is one that decrypts.

**Schedule.** With `BACKUP_SCHEDULE_ENABLED=true` (the compose default), the
worker checks every hour and takes a backup when the newest one is older than
`BACKUP_INTERVAL_SECONDS` (one day). Restarting the worker does not take an
extra one. For a local checkout it is off by default, because the first backup
creates a key in your keychain. Turn it on in `.env`, or run `backup create`
from cron.

**Rotation.** After each backup, rotation keeps the newest backup of each of
the last `BACKUP_KEEP_DAILY` (7) days and the last `BACKUP_KEEP_WEEKLY` (4) ISO
weeks that have one, and deletes the rest. Days and weeks without a backup do
not count, so a machine that was off for two weeks comes back to its last good
backups intact. The newest backup is never rotated away. `backup list` shows
why each one is kept. `backup rotate --dry-run` previews a rotation.

**Why not `pg_dump` or WAL archiving.** For one person's database a logical
dump is small and fast. The images carry no PostgreSQL client, and a `pg_dump`
must be at least as new as the server. WAL archiving would add point-in-time
recovery, at the cost of a second moving part to run and monitor. Rebuilding
the schema from the migrations also means every restore checks that the
migrations still apply.

## The backup key

The first backup creates a random 256-bit key and stores it in the secret
store as `cred://backup/encryption-key` (`BACKUP_KEY_REF`): the OS keychain
locally, or `/var/lib/personalos/secrets/backup.encryption-key` on the
`personalos-secrets` volume in compose.

```bash
python -m personalos.cli backup key export     # prints the key to stdout
python -m personalos.cli backup key import     # on another machine; asks for it
```

Without the key, no backup can be restored. Anyone with the key and a backup
can read everything in it. Keep the key in a password manager, not next to the
backups. `docker compose down -v` deletes the secrets volume and the key with
it.

## Restoring

Restore into an empty database, or pass `--replace` to overwrite one.

1. **Stop everything that writes.** `docker compose stop api worker`, or stop
   the local API and worker.
2. **New machine only:** install PersonalOS, then import the key:
   `python -m personalos.cli backup key import`. Copy the backup file over.
3. **Restore.**

   ```bash
   # Into a new, empty database (recommended: check it, then switch DATABASE_URL to it)
   createdb personalos_restored
   python -m personalos.cli backup restore personalos-20261130T030000000000Z.pobak \
       --database-url postgresql://personalos:...@127.0.0.1:5432/personalos_restored

   # Or over the current database. It is backed up first, unless --no-safety-backup.
   python -m personalos.cli backup restore latest --replace
   ```

   In compose:
   `docker compose run --rm worker python -m personalos.cli backup restore latest --replace`.

   The restore:

   1. decrypts the whole file first and checks its row counts, so a damaged
      backup is refused before anything is dropped;
   2. runs the migrations up to the revision the backup was taken at;
   3. loads every table's rows in one transaction and checks the counts again
      before committing;
   4. runs `alembic upgrade head`. This is the migration check. If the backup
      came from an older version of PersonalOS, its data is migrated forward
      here, and a migration that cannot apply to real data fails here rather
      than on your next start.

   It prints the revisions it went from and to, and the rows per table.
4. **Reconnect Google (J1).** On a new machine, or after a keychain reset, the
   restored `cred://` references point at secrets that are not there. Run
   `python -m personalos.cli auth google-client` and then
   `python -m personalos.cli auth google`, exactly as during onboarding. Until
   you do, Gmail and Calendar show as needing a reconnect. The API token is not
   in the database either: `auth token` makes a new one.
5. **Start the API and worker, and review every pending approval before
   approving it.** Work done after the backup was taken is not in it. An
   approval you gave after the backup shows as pending again, and the backup
   has no record that the action ran. Approving it again sends the email or
   submits the application a second time: nothing checks the provider first,
   because the restored database has no record of an attempt to check. Look
   in Gmail's Sent folder, or on the job board, before you approve.

`backup verify <file>` does steps 1 and 3's checks without restoring.

## Recovery objectives

**How much can be lost (RPO): up to one day.** With the daily schedule, a
failure loses whatever changed since the last backup: at most
`BACKUP_INTERVAL_SECONDS`, plus up to an hour for the worker's next check. If
the disk itself fails, it is everything since the last backup that was copied
off the machine. Shorten the interval, or run `backup create` before risky
changes such as an upgrade.

Some of the loss repairs itself after a restore:

- **Recruiter mail** is read again. The inbox poller resumes from the restored
  cursor, or re-reads the last `GMAIL_BACKFILL_DAYS` if Gmail has expired that
  cursor, and re-imports the messages.
- **Job postings** reappear on the next search.

Other changes are lost and must be redone:

- applications you added or moved;
- drafts generated since the backup;
- approvals you gave;
- the audit entries for those actions.

**How long a restore takes (RTO): minutes.** These are estimates for a single
user's data, not measurements. A database of a few tens of MB should restore
in under a minute. Most of that time is the migrations, which run twice:
once up to the backup's revision, and once to head. Time grows roughly in
proportion to size. Add the time to stop the services, copy the file and
reconnect Google, about five to ten minutes in all. To measure it on your own
data, time a restore into a scratch database:

```bash
time python -m personalos.cli backup restore latest --database-url postgresql://.../scratch
```

## Retention

Without a policy, the event log, checkpoints, drafts and outbox grow without
bound. The worker runs the retention sweep once a day
(`RETENTION_SWEEP_SECONDS`, `RETENTION_ENABLED=true` by default), and
`retention run` runs it by hand. Each class has its own period, in days. A
period of `0` keeps that class forever.

| Class | Setting (default) | Removed once older than the period | Always kept |
| --- | --- | --- | --- |
| Processed events | `RETENTION_PROCESSED_EVENTS_DAYS` (30) | Outbox rows already delivered. Consumer inbox rows (`consumed_events`) whose event is no longer in the outbox. | Undelivered and failed outbox rows, and the inbox rows that guard them. 30 days is longer than `GMAIL_BACKFILL_DAYS`, so a mailbox resync still finds the rows that make it a no-op. |
| Workflow history | `RETENTION_WORKFLOW_HISTORY_DAYS` (90) | Progress events of workflows with nothing pending or running. Checkpoint history behind the newest two checkpoints of completed runs. | Application lifecycle events (an application's history, kept as long as it is). The newest checkpoint of every thread, which the status view reads. Everything of a running workflow. |
| Failed payloads | `RETENTION_FAILED_PAYLOADS_DAYS` (90) | Dead-lettered and quarantined outbox rows. Checkpoint history behind the newest two checkpoints of failed or cancelled runs. | The newest checkpoint and its writes, so a failure's error and its Retry stay. |
| Email content | `RETENTION_EMAIL_CONTENT_DAYS` (30) | The subject, sender and summary stored with a recruiter message, and its embedding. | The message id, thread id and classification. The message itself stays in Gmail and is fetched again by id when it is needed (J3). Commitments read out of it. |
| Drafts | `RETENTION_DRAFTS_DAYS` (180) | Superseded resume and cover-letter versions. | The newest version of each draft. Any version whose id appears in an executed action's record, the audit trail or the outbox. Every version on an application that was submitted. Every recruiter reply (each version is a separate reply that may have been sent). |
| Retired evidence | `RETENTION_RETIRED_EVIDENCE_DAYS` (30) | Evidence chunks a newer resume no longer contains, once no remaining draft cites them. | Active evidence. Any chunk a remaining artifact version cites. |
| Closed postings | `RETENTION_CLOSED_POSTINGS_DAYS` (30) | Job postings closed (missing from two successful crawls of their board in a row) longer than the period, and their embeddings and `posting_matches` rows. | Open postings. Any posting an application points to (`applications.job_posting_id`), however long ago it closed. |
| Recommendations | `RETENTION_RECOMMENDATIONS_DAYS` (730) | A recommendation ledger chain -- the recommendation, the corrections of it, and every decision and outcome recorded against them -- once every one of those is older than the period. | Any chain with a decision or outcome newer than the period. A chain is never split: the report never sees an outcome without its recommendation. |

Retention never removes the audit trail: `audit_events`, `policy_decisions`,
`approvals` and `tool_executions`. It never removes an application, nor the
job posting one points to.

Each class runs in its own transaction, and a rule that fails is retried on the
next pass. Every rule matches rows by age and by state, and removes or rewrites
them so they no longer match. A second pass therefore finds nothing more to
remove. Each pass logs one line, `retention removed N row(s)`, with a
`retention` field giving the count per class and table. `retention run
--dry-run` prints the same counts and changes nothing. A dry run counts each
class against the data as it stands, so evidence that only an expiring draft
cites is counted on the pass after that draft goes.

Backups are not retention's concern. Rotation handles them, and data that
retention removed can still be in older backups until those rotate away.

## Traces and logs

Neither is in PostgreSQL. In the compose stack:

- **Traces** go to the collector, which only logs a summary of each batch
  (`deploy/otel/collector.yaml`) and stores none. If you add an exporter to
  Jaeger or Tempo, set the retention there.
- **Container logs**, the collector's included, are rotated by Docker at 5
  files of 10 MB per container (`x-logging` in `docker-compose.yml`).
- **Metrics** are kept for 15 days by Prometheus (`--profile monitoring`).

A local run logs to stderr, so its retention is whatever your terminal or
process manager keeps. Logs and spans are redacted before they are written.

## Purging your data

`purge` deletes data on purpose, now. Each command first prints what it would
delete, table by table, and then asks you to type `purge <scope>` to confirm.
`--dry-run` only prints. `--yes` skips the question, for scripts. `--actor`
selects whose data (default `API_ACTOR`), as in the other CLI commands.

| Command | Deletes | Keeps |
| --- | --- | --- |
| `purge application <id>` | The application and everything derived from it: its drafts, recruiter messages with their commitments and embeddings, status history and projection, follow-up checkpoints, outbox events about it, and the recommendation ledger's record of it (its outcomes, and the follow-up, reply and prep recommendations made for it). | Other applications. The job posting. Evidence. The audit trail, which still records that actions happened. |
| `purge email` | Every recruiter message of yours, with commitments and embeddings, every recruiter-reply draft, and the inbox's `email.*` events. | Applications, in whatever status mail moved them to. The mailbox cursor, so the next poll does not import the same mail again. Run `auth google --revoke` to stop polling. |
| `purge outcomes` | Your recommendation ledger: every recommendation, correction, decision and outcome. | Applications and postings. The ledger starts again empty. |
| `purge all` | Every row of every table, the audit trail included. | Connection references (`credentials`) and the users they belong to. `auth google --revoke` removes them and their keychain entries. |

Every purge, in the same transaction, appends one audit entry:
`action = data.purged` and `target_ref = purge:<scope>`, recorded with who ran
it and when. The entry never records what was removed: not the application id,
no counts, no content. An application of someone else's is "not found", like
a missing one.

A purge does not reach backups. Data you purged is still in every backup taken
before the purge. To remove it from those too, delete them from `BACKUP_DIR`.

## What is tested

- `tests/migrations/test_backup_restore.py` (PostgreSQL, in CI) backs up a
  seeded database and restores it into a fresh one. It compares row counts for
  every table and key records field by field: applications, evidence with
  their vectors, drafts, approvals, audit events, credential references and
  messages. It checks that the backup holds credential references but not the
  refresh token. It checks that the scan does flag a token written straight
  into a row. It checks that a non-empty target is refused, that `--replace`
  first backs up the database it replaces, and that a damaged file is refused
  before anything is touched. It restores a backup taken at the previous
  migration and migrates it to head.
- `tests/unit/test_backup_format.py` covers encryption, tamper and truncation
  detection, rotation, and the scan.
- `tests/unit/test_retention.py` runs retention twice. Expired rows are removed
  exactly once, the audit trail is never touched even under a one-day policy,
  evidence cited by a remaining draft is kept, and drafts linked to actions,
  submissions and replies are kept.
- `tests/unit/test_purge.py` purges one application and checks that the other
  application is intact. It checks that exactly one audit entry is written,
  without the application's id, and that the CLI deletes nothing unless you
  confirm.
- `scripts/smoke_compose.py` takes and verifies a backup inside the running
  compose stack, and dry-runs retention.
