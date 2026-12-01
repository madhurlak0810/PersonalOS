"""Encrypted logical backups of the PostgreSQL database, and restoring them.

**What a backup is.** Every table in the `public` schema except
`alembic_version`, dumped with `COPY ... TO STDOUT` inside one
`REPEATABLE READ` transaction, so the tables are a consistent snapshot of one
moment, exactly as `pg_dump` takes them. The schema is not dumped: the backup
records the Alembic revision the database was at, and a restore rebuilds the
schema by running the migrations to that revision, loads the rows, and then
migrates to head. That last step is the check that the migrations apply
cleanly to the restored data, and it is part of every restore rather than a
separate procedure someone has to remember.

Why not `pg_dump`: the images carry no PostgreSQL client, a `pg_dump` must be
at least as new as the server, and the schema is already fully described by
the migrations. A single user's database is small enough that a logical dump
is the right tool; WAL archiving would buy point-in-time recovery at the price
of a second moving part. See docs/BACKUP_AND_RETENTION.md for the recovery
objectives that follow from this choice.

**What is in it.** Rows only. The database holds credentials as `cred://`
references, never values (`personalos.domain.credentials`), so a backup holds
references too: restoring one on a new machine means connecting Google again.
`verify` scans a backup with the redaction patterns and reports any line that
looks like a credential, by table and row number only.

**File format** (`*.pobak`)::

    POBAK1\\n
    <header: one line of JSON, unencrypted: format, created_at, alembic_revision, cipher>\\n
    <chunk>*   4-byte big-endian length, then AES-256-GCM ciphertext of up to 1 MiB

The plaintext is gzip-compressed. Each chunk's nonce is a per-file random
prefix, the chunk's counter and a last-chunk flag, and the magic and header
are every chunk's associated data, so a header edited, chunks reordered, or a
file cut short all fail to decrypt rather than restoring something partial.

Inside, for each table: a JSON line `{"table": ..., "columns": [...]}`, the
`COPY` text rows, and a `\\.` line; then a JSON trailer with every table's row
count, which a restore and `verify` check against what they read.
"""

import base64
import io
import json
import logging
import os
import secrets
import struct
import zlib
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import IO, Any

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.pool import NullPool

from personalos.domain.backups import (
    BackupDecryptionFailed,
    BackupError,
    BackupInfo,
    RestoreTargetNotEmpty,
    RotationPlan,
    backup_file_name,
    parse_backup_file_name,
    plan_rotation,
)
from personalos.domain.redaction import Redactor, default_redactor

logger = logging.getLogger(__name__)

#: The repository (or, in an image, `/app`). Backups are refused inside it.
REPO_ROOT = Path(__file__).resolve().parents[2]
MIGRATIONS_DIR = REPO_ROOT / "migrations"

MAGIC = b"POBAK1\n"
FORMAT_VERSION = 1
CIPHER = "AES-256-GCM"
KEY_BYTES = 32
CHUNK_BYTES = 1024 * 1024
_NONCE_PREFIX_BYTES = 7
_LENGTH = struct.Struct(">I")
_MAX_CIPHERTEXT = CHUNK_BYTES + 16
#: The line that ends one table's rows. `COPY`'s text format escapes every
#: backslash in a value, so no row can be exactly this.
END_OF_TABLE = b"\\.\n"

#: Never dumped: the schema's own bookkeeping, rebuilt by the migrations.
_SKIPPED_TABLES = frozenset({"alembic_version"})


# ---------------------------------------------------------------------------
# Keys
# ---------------------------------------------------------------------------


def generate_backup_key() -> str:
    """A new random 256-bit key, as the base64 text the secret store holds."""
    return base64.urlsafe_b64encode(secrets.token_bytes(KEY_BYTES)).decode("ascii")


def decode_backup_key(text: str) -> bytes:
    """The raw key from its stored text form; a malformed key is a `BackupError`."""
    try:
        key = base64.urlsafe_b64decode(text.strip().encode("ascii"))
    except (ValueError, UnicodeEncodeError) as exc:
        raise BackupError("the backup key is not valid base64") from exc
    if len(key) != KEY_BYTES:
        raise BackupError(f"the backup key must be {KEY_BYTES} bytes")
    return key


# ---------------------------------------------------------------------------
# The encrypted container
# ---------------------------------------------------------------------------


def _nonce(prefix: bytes, counter: int, last: bool) -> bytes:
    return prefix + counter.to_bytes(4, "big") + (b"\x01" if last else b"\x00")


class EncryptingWriter:
    """Compresses and encrypts what is written to it, as one backup file body.

    `close()` writes the final chunk; a file whose writer was never closed is
    missing it, and does not decrypt.
    """

    def __init__(self, sink: IO[bytes], key: bytes, header: Mapping[str, Any]):
        """Write the magic and `header` to `sink` now; the body follows as it is written."""
        if len(key) != KEY_BYTES:
            raise BackupError(f"the backup key must be {KEY_BYTES} bytes")
        self._sink = sink
        self._aead = AESGCM(key)
        self._prefix = secrets.token_bytes(_NONCE_PREFIX_BYTES)
        header_line = json.dumps(
            {**header, "nonce_prefix": base64.b64encode(self._prefix).decode("ascii")},
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        if b"\n" in header_line:
            raise BackupError("a backup header cannot span lines")
        self._aad = MAGIC + header_line + b"\n"
        sink.write(self._aad)
        self._compressor = zlib.compressobj(level=6, wbits=31)  # gzip
        self._pending = bytearray()
        self._counter = 0
        self._closed = False

    def write(self, data: bytes) -> int:
        """Add plaintext."""
        if self._closed:
            raise ValueError("write to a closed backup")
        self._pending += self._compressor.compress(bytes(data))
        while len(self._pending) > CHUNK_BYTES:
            self._emit(bytes(self._pending[:CHUNK_BYTES]), last=False)
            del self._pending[:CHUNK_BYTES]
        return len(data)

    def close(self) -> None:
        """Flush the compressor and write the final, flagged chunk."""
        if self._closed:
            return
        self._pending += self._compressor.flush()
        while len(self._pending) > CHUNK_BYTES:
            self._emit(bytes(self._pending[:CHUNK_BYTES]), last=False)
            del self._pending[:CHUNK_BYTES]
        self._emit(bytes(self._pending), last=True)
        self._pending.clear()
        self._closed = True

    def _emit(self, plaintext: bytes, *, last: bool) -> None:
        ciphertext = self._aead.encrypt(
            _nonce(self._prefix, self._counter, last), plaintext, self._aad
        )
        self._sink.write(_LENGTH.pack(len(ciphertext)))
        self._sink.write(ciphertext)
        self._counter += 1


def read_header(source: IO[bytes]) -> tuple[dict, bytes]:
    """The header of a backup, and the bytes its chunks are authenticated with."""
    magic = source.read(len(MAGIC))
    if magic != MAGIC:
        raise BackupError("not a PersonalOS backup (bad magic)")
    line = source.readline(64 * 1024)
    if not line.endswith(b"\n"):
        raise BackupError("not a PersonalOS backup (no header)")
    try:
        header = json.loads(line)
    except ValueError as exc:
        raise BackupError("not a PersonalOS backup (bad header)") from exc
    if not isinstance(header, dict) or header.get("format") != FORMAT_VERSION:
        raise BackupError(f"unsupported backup format {header.get('format')!r}")
    if header.get("cipher") != CIPHER:
        raise BackupError(f"unsupported backup cipher {header.get('cipher')!r}")
    return header, magic + line


def _nonce_prefix(header: Mapping[str, Any]) -> bytes:
    try:
        prefix = base64.b64decode(header["nonce_prefix"])
    except (KeyError, ValueError) as exc:
        raise BackupError("not a PersonalOS backup (no nonce)") from exc
    if len(prefix) != _NONCE_PREFIX_BYTES:
        raise BackupError("not a PersonalOS backup (bad nonce)")
    return prefix


def _read_chunk(source: IO[bytes]) -> bytes:
    length_bytes = source.read(_LENGTH.size)
    if len(length_bytes) != _LENGTH.size:
        raise BackupDecryptionFailed("the backup ends before its last chunk: it is truncated")
    (length,) = _LENGTH.unpack(length_bytes)
    if length > _MAX_CIPHERTEXT:
        raise BackupDecryptionFailed()
    ciphertext = source.read(length)
    if len(ciphertext) != length:
        raise BackupDecryptionFailed("the backup ends inside a chunk: it is truncated")
    return ciphertext


def _open_chunk(
    aead: AESGCM, prefix: bytes, counter: int, ciphertext: bytes, aad: bytes
) -> tuple[bytes, bool]:
    """The chunk's plaintext, and whether it is flagged as the last one."""
    for last in (False, True):
        try:
            return aead.decrypt(_nonce(prefix, counter, last), ciphertext, aad), last
        except InvalidTag:
            continue
    raise BackupDecryptionFailed()


def decrypted_chunks(source: IO[bytes], key: bytes) -> Iterator[bytes]:
    """The decompressed plaintext of a backup, chunk by chunk, authenticated as it goes.

    Raises `BackupDecryptionFailed` on a wrong key, any change to the file, or
    a file that ends before its final chunk.
    """
    header, aad = read_header(source)
    prefix = _nonce_prefix(header)
    aead = AESGCM(key)
    decompressor = zlib.decompressobj(wbits=31)
    counter = 0
    last = False
    while not last:
        plaintext, last = _open_chunk(aead, prefix, counter, _read_chunk(source), aad)
        counter += 1
        try:
            data = decompressor.decompress(plaintext)
            if last:
                data += decompressor.flush()
        except zlib.error as exc:
            raise BackupDecryptionFailed("the backup's contents are not valid gzip") from exc
        if data:
            yield data
    if source.read(1):
        raise BackupDecryptionFailed("the backup has data after its last chunk")


class _ChunkStream(io.RawIOBase):
    """A readable stream over an iterator of byte chunks, so it can be line-buffered."""

    def __init__(self, chunks: Iterator[bytes]):
        self._chunks = chunks
        self._buffer = b""

    def readable(self) -> bool:
        return True

    def readinto(self, target) -> int:
        while not self._buffer:
            try:
                self._buffer = next(self._chunks)
            except StopIteration:
                return 0
        size = min(len(target), len(self._buffer))
        target[:size] = self._buffer[:size]
        self._buffer = self._buffer[size:]
        return size


def open_plaintext(source: IO[bytes], key: bytes) -> io.BufferedReader:
    """A line-readable stream of a backup's decrypted, decompressed contents."""
    return io.BufferedReader(_ChunkStream(decrypted_chunks(source, key)), buffer_size=CHUNK_BYTES)


# ---------------------------------------------------------------------------
# Dump and load
# ---------------------------------------------------------------------------


def _quote(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _tables_in_dependency_order(cursor) -> list[str]:
    """Every table of `public` but the skipped ones, each after the tables it references."""
    cursor.execute(
        "SELECT c.relname FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace "
        "WHERE n.nspname = 'public' AND c.relkind IN ('r', 'p') ORDER BY c.relname"
    )
    tables = [name for (name,) in cursor.fetchall() if name not in _SKIPPED_TABLES]
    cursor.execute(
        "SELECT child.relname, parent.relname FROM pg_constraint k "
        "JOIN pg_class child ON child.oid = k.conrelid "
        "JOIN pg_class parent ON parent.oid = k.confrelid "
        "JOIN pg_namespace n ON n.oid = child.relnamespace "
        "WHERE k.contype = 'f' AND n.nspname = 'public'"
    )
    depends: dict[str, set[str]] = {table: set() for table in tables}
    for child, parent in cursor.fetchall():
        if child in depends and parent in depends and child != parent:
            depends[child].add(parent)
    ordered: list[str] = []
    placed: set[str] = set()
    while len(ordered) < len(tables):
        ready = [t for t in tables if t not in placed and depends[t] <= placed]
        if not ready:  # a cycle: the rest in name order; the load defers nothing, so say so
            raise BackupError(
                "foreign keys between "
                + ", ".join(sorted(set(tables) - placed))
                + " form a cycle; the backup cannot order them"
            )
        for table in ready:
            ordered.append(table)
            placed.add(table)
    return ordered


def _columns(cursor, table: str) -> list[str]:
    cursor.execute(
        "SELECT a.attname FROM pg_attribute a "
        "JOIN pg_class c ON c.oid = a.attrelid JOIN pg_namespace n ON n.oid = c.relnamespace "
        "WHERE n.nspname = 'public' AND c.relname = %s AND a.attnum > 0 "
        "AND NOT a.attisdropped AND a.attgenerated = '' ORDER BY a.attnum",
        (table,),
    )
    return [name for (name,) in cursor.fetchall()]


def _alembic_revision(cursor) -> str | None:
    cursor.execute(
        "SELECT 1 FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace "
        "WHERE n.nspname = 'public' AND c.relname = 'alembic_version'"
    )
    if cursor.fetchone() is None:
        return None
    cursor.execute("SELECT version_num FROM alembic_version")
    row = cursor.fetchone()
    return row[0] if row else None


class _CountingWriter:
    """Passes `COPY` output on to the backup, counting the rows."""

    def __init__(self, sink: EncryptingWriter):
        self._sink = sink
        self.rows = 0

    def write(self, data) -> int:
        data = data.encode("utf-8") if isinstance(data, str) else bytes(data)
        self.rows += data.count(b"\n")
        return self._sink.write(data)


class _SectionReader:
    """Feeds one table's rows to `COPY ... FROM STDIN`, stopping at its end marker."""

    def __init__(self, stream: io.BufferedReader, table: str):
        self._stream = stream
        self._table = table
        self._buffer = b""
        self._done = False
        self.rows = 0

    def _fill(self) -> None:
        line = self._stream.readline()
        if not line:
            raise BackupError(f"the backup ends inside table {self._table}")
        if line == END_OF_TABLE:
            self._done = True
            return
        if not line.endswith(b"\n"):
            raise BackupError(f"the backup ends inside table {self._table}")
        self.rows += 1
        self._buffer += line

    def read(self, size: int = -1) -> bytes:
        limit = CHUNK_BYTES if size is None or size < 0 else size
        while not self._done and len(self._buffer) < limit:
            self._fill()
        data, self._buffer = self._buffer[:limit], self._buffer[limit:]
        return data

    def readline(self, size: int = -1) -> bytes:
        if not self._buffer and not self._done:
            self._fill()
        cut = self._buffer.find(b"\n")
        cut = len(self._buffer) if cut < 0 else cut + 1
        data, self._buffer = self._buffer[:cut], self._buffer[cut:]
        return data

    def drain(self) -> None:
        while not self._done:
            self._fill()
        self._buffer = b""


def _json_line(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8") + b"\n"


def _read_json_line(stream: io.BufferedReader) -> dict:
    line = stream.readline()
    if not line:
        raise BackupError("the backup ends before its trailer")
    try:
        value = json.loads(line)
    except ValueError as exc:
        raise BackupError("the backup's contents are malformed") from exc
    if not isinstance(value, dict):
        raise BackupError("the backup's contents are malformed")
    return value


def dump_database(engine: Engine, sink: IO[bytes], key: bytes, *, created_at: datetime) -> dict:
    """Write an encrypted backup of `engine`'s database to `sink`. Returns its trailer."""
    raw = engine.raw_connection()
    try:
        cursor = raw.cursor()
        cursor.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
        revision = _alembic_revision(cursor)
        tables = _tables_in_dependency_order(cursor)
        writer = EncryptingWriter(
            sink,
            key,
            {
                "format": FORMAT_VERSION,
                "cipher": CIPHER,
                "created_at": created_at.isoformat(),
                "alembic_revision": revision,
            },
        )
        counts: dict[str, int] = {}
        for table in tables:
            columns = _columns(cursor, table)
            writer.write(_json_line({"table": table, "columns": columns}))
            counter = _CountingWriter(writer)
            column_list = ", ".join(_quote(column) for column in columns)
            cursor.copy_expert(f"COPY public.{_quote(table)} ({column_list}) TO STDOUT", counter)
            writer.write(END_OF_TABLE)
            counts[table] = counter.rows
        trailer = {
            "trailer": {
                "format": FORMAT_VERSION,
                "created_at": created_at.isoformat(),
                "alembic_revision": revision,
                "tables": tables,
                "row_counts": counts,
            }
        }
        writer.write(_json_line(trailer))
        writer.close()
        raw.rollback()
        return trailer["trailer"]
    finally:
        raw.close()


@dataclass
class BackupContents:
    """What reading a whole backup found."""

    header: dict
    trailer: dict
    #: Rows read per table.
    row_counts: dict[str, int] = field(default_factory=dict)
    #: `(table, row number)` of every row the redaction patterns flagged.
    credential_findings: list[tuple[str, int]] = field(default_factory=list)


def read_backup(
    path: Path | str, key: bytes, *, redactor: Redactor | None = None
) -> BackupContents:
    """Decrypt and read a whole backup, checking its row counts; optionally scan it.

    With a `redactor`, every row is run through its patterns, and every row
    the redactor would change is reported -- by table and row number, never
    by value.
    """
    with open(path, "rb") as source:
        header, _ = read_header(source)
        source.seek(0)
        stream = open_plaintext(source, key)
        counts: dict[str, int] = {}
        findings: list[tuple[str, int]] = []
        while True:
            section = _read_json_line(stream)
            if "trailer" in section:
                trailer = section["trailer"]
                break
            table = section.get("table")
            if not isinstance(table, str):
                raise BackupError("the backup's contents are malformed")
            rows = 0
            while True:
                line = stream.readline()
                if not line:
                    raise BackupError(f"the backup ends inside table {table}")
                if line == END_OF_TABLE:
                    break
                rows += 1
                if redactor is not None:
                    text = line.decode("utf-8", errors="replace")
                    if redactor.redact_text(text) != text:
                        findings.append((table, rows))
            counts[table] = rows
        if stream.read(1):
            raise BackupError("the backup has data after its trailer")
    _check_counts(trailer, counts)
    return BackupContents(
        header=header, trailer=trailer, row_counts=counts, credential_findings=findings
    )


def _check_counts(trailer: Mapping[str, Any], counts: Mapping[str, int]) -> None:
    expected = trailer.get("row_counts") or {}
    if dict(expected) != dict(counts):
        raise BackupError("the backup's row counts do not match its contents")


# ---------------------------------------------------------------------------
# Restore
# ---------------------------------------------------------------------------


def _alembic_config():
    from alembic.config import Config

    config = Config()
    config.set_main_option("script_location", str(MIGRATIONS_DIR))
    return config


def head_revision() -> str:
    """The newest migration in this checkout."""
    from alembic.script import ScriptDirectory

    return ScriptDirectory.from_config(_alembic_config()).get_current_head()


def migrate(engine: Engine, revision: str) -> None:
    """`alembic upgrade <revision>` against `engine`, whatever DATABASE_URL says."""
    from alembic import command

    config = _alembic_config()
    with engine.begin() as connection:
        config.attributes["connection"] = connection
        command.upgrade(config, revision)


def public_tables(engine: Engine) -> list[str]:
    """Every table in the target's `public` schema."""
    raw = engine.raw_connection()
    try:
        cursor = raw.cursor()
        cursor.execute(
            "SELECT c.relname FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace "
            "WHERE n.nspname = 'public' AND c.relkind IN ('r', 'p') ORDER BY c.relname"
        )
        tables = [name for (name,) in cursor.fetchall()]
        raw.rollback()
        return tables
    finally:
        raw.close()


def _wipe_public_schema(engine: Engine) -> None:
    raw = engine.raw_connection()
    try:
        cursor = raw.cursor()
        cursor.execute("DROP SCHEMA public CASCADE")
        cursor.execute("CREATE SCHEMA public")
        raw.commit()
    finally:
        raw.close()


@dataclass(frozen=True)
class RestoreReport:
    """What a restore did."""

    backup: str
    #: The revision the backup was taken at, which the schema was built to.
    from_revision: str
    #: The revision the database is at now: head, after the migration check.
    to_revision: str
    row_counts: Mapping[str, int]

    def as_dict(self) -> dict:
        """Plain data for the CLI."""
        return {
            "backup": self.backup,
            "from_revision": self.from_revision,
            "to_revision": self.to_revision,
            "tables": len(self.row_counts),
            "rows": sum(self.row_counts.values()),
            "row_counts": dict(sorted(self.row_counts.items())),
        }


def restore_database(
    path: Path | str, engine: Engine, key: bytes, *, replace: bool = False
) -> RestoreReport:
    """Restore the backup at `path` into `engine`'s database, then migrate it to head.

    The target must have no tables, unless `replace`, which drops its `public`
    schema first. The rows are loaded in one transaction and their counts
    checked against the backup's trailer before it commits, so a damaged
    backup leaves the schema built but no rows in it. Then `alembic upgrade
    head` runs: a migration that cannot apply to the restored data fails here.
    """
    with open(path, "rb") as source:
        header, _ = read_header(source)
    revision = header.get("alembic_revision")
    if not revision:
        raise BackupError("the backup does not say which migration its database was at")

    existing = public_tables(engine)
    if existing:
        if not replace:
            raise RestoreTargetNotEmpty(
                f"the target database has {len(existing)} table(s); pass --replace to overwrite it"
            )
        _wipe_public_schema(engine)

    migrate(engine, revision)

    raw = engine.raw_connection()
    try:
        counts = _load_rows(raw.cursor(), path, key, revision)
        raw.commit()
    except Exception:
        raw.rollback()
        raise
    finally:
        raw.close()

    head = head_revision()
    migrate(engine, head)
    return RestoreReport(
        backup=Path(path).name, from_revision=revision, to_revision=head, row_counts=counts
    )


def _load_rows(cursor, path: Path | str, key: bytes, revision: str) -> dict[str, int]:
    """COPY every table's rows in, check the counts, and move the sequences past them."""
    loaded = [name for name in public_tables_with(cursor) if name not in _SKIPPED_TABLES]
    if loaded:
        # Migrations may seed rows; the backup's rows are the whole truth.
        cursor.execute("TRUNCATE " + ", ".join(f"public.{_quote(t)}" for t in loaded) + " CASCADE")
    counts: dict[str, int] = {}
    with open(path, "rb") as source:
        stream = open_plaintext(source, key)
        while True:
            section = _read_json_line(stream)
            if "trailer" in section:
                trailer = section["trailer"]
                break
            table, columns = section.get("table"), section.get("columns")
            if not isinstance(table, str) or not isinstance(columns, list):
                raise BackupError("the backup's contents are malformed")
            if table not in loaded:
                raise BackupError(
                    f"the backup has table {table}, which migration {revision} does not create"
                )
            reader = _SectionReader(stream, table)
            column_list = ", ".join(_quote(column) for column in columns)
            cursor.copy_expert(f"COPY public.{_quote(table)} ({column_list}) FROM STDIN", reader)
            reader.drain()
            counts[table] = reader.rows
        if stream.read(1):
            raise BackupError("the backup has data after its trailer")
    _check_counts(trailer, counts)
    _reset_sequences(cursor)
    return counts


def public_tables_with(cursor) -> list[str]:
    """`public_tables`, on an open cursor."""
    cursor.execute(
        "SELECT c.relname FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace "
        "WHERE n.nspname = 'public' AND c.relkind IN ('r', 'p') ORDER BY c.relname"
    )
    return [name for (name,) in cursor.fetchall()]


def _reset_sequences(cursor) -> None:
    """Move every serial or identity column's sequence past the restored rows."""
    cursor.execute(
        "SELECT table_name, column_name FROM information_schema.columns "
        "WHERE table_schema = 'public' "
        "AND (column_default LIKE 'nextval(%' OR is_identity = 'YES')"
    )
    for table, column in cursor.fetchall():
        cursor.execute(
            f"SELECT setval(pg_get_serial_sequence(%s, %s), "
            f"COALESCE(MAX({_quote(column)}), 1), MAX({_quote(column)}) IS NOT NULL) "
            f"FROM public.{_quote(table)}",
            (f"public.{_quote(table)}", column),
        )


# ---------------------------------------------------------------------------
# The backup directory
# ---------------------------------------------------------------------------


def default_backup_dir() -> Path:
    """`$XDG_DATA_HOME/personalos/backups`, or `~/.local/share/personalos/backups`."""
    base = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(base) / "personalos" / "backups"


def check_backup_dir(directory: Path) -> Path:
    """`directory`, resolved, unless it is inside the repository."""
    resolved = directory.expanduser().resolve()
    if resolved == REPO_ROOT or REPO_ROOT in resolved.parents:
        raise BackupError(
            f"BACKUP_DIR {resolved} is inside the repository ({REPO_ROOT}); backups must be "
            "written outside it, where they cannot be committed or shipped in an image"
        )
    return resolved


@dataclass(frozen=True)
class CreatedBackup:
    """A backup just written, and what rotation did after it."""

    info: BackupInfo
    rotation: RotationPlan
    credential_findings: tuple[tuple[str, int], ...] = ()

    def as_dict(self) -> dict:
        """Plain data for the CLI."""
        return {
            "backup": self.info.name,
            "path": self.info.path,
            "size_bytes": self.info.size_bytes,
            "alembic_revision": self.info.alembic_revision,
            "rows": sum(self.info.row_counts.values()),
            "credential_findings": [
                {"table": table, "row": row} for table, row in self.credential_findings
            ],
            "rotated_away": list(self.rotation.delete),
        }


class BackupService:
    """Creates, lists, rotates, verifies and restores the backups in one directory."""

    def __init__(
        self,
        database_url: str,
        directory: Path | str,
        key: Callable[[], bytes],
        *,
        keep_daily: int = 7,
        keep_weekly: int = 4,
        clock: Callable[[], datetime] = datetime.utcnow,
        redactor: Redactor | None = None,
    ):
        """`key` is called when a backup is written or read, never before.

        So listing backups needs no key, and a missing key fails the one
        operation that needs it, with a message that says how to get it back.
        """
        self.database_url = database_url
        self.directory = check_backup_dir(Path(directory))
        self.key = key
        self.keep_daily = keep_daily
        self.keep_weekly = keep_weekly
        self.clock = clock
        self.redactor = redactor or default_redactor()

    def _engine(self, url: str | None = None) -> Engine:
        return create_engine(url or self.database_url, poolclass=NullPool)

    def _ensure_directory(self) -> None:
        self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        try:
            os.chmod(self.directory, 0o700)
        except OSError:  # a bind mount we do not own: its own permissions apply
            pass

    # -- create ------------------------------------------------------------

    def create(self, *, rotate: bool = True) -> CreatedBackup:
        """Dump the database into a new backup, read it back, and rotate.

        The file is written as `*.partial` and renamed only once it has been
        read back whole with the key: a backup that is listed is one that
        decrypts. Rows the redaction patterns flag are reported (and logged as
        a warning, by table and row number only).
        """
        key = self.key()
        self._ensure_directory()
        created_at = self.clock()
        final = self.directory / backup_file_name(created_at)
        partial = final.with_name(final.name + ".partial")
        engine = self._engine()
        try:
            fd = os.open(partial, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "wb") as sink:
                dump_database(engine, sink, key, created_at=created_at)
                sink.flush()
                os.fsync(sink.fileno())
            contents = read_backup(partial, key, redactor=self.redactor)
            os.replace(partial, final)
        except BaseException:
            partial.unlink(missing_ok=True)
            raise
        finally:
            engine.dispose()
        if contents.credential_findings:
            logger.warning(
                "backup %s has %d row(s) that look like credential material",
                final.name,
                len(contents.credential_findings),
                extra={
                    "backup_findings": [
                        {"table": table, "row": row} for table, row in contents.credential_findings
                    ]
                },
            )
        plan = self.rotate() if rotate else RotationPlan()
        info = self._info(final, header=contents.header, trailer=contents.trailer)
        logger.info(
            "backup %s written (%d bytes, %d rows); rotation removed %d",
            final.name,
            info.size_bytes,
            sum(info.row_counts.values()),
            len(plan.delete),
        )
        return CreatedBackup(
            info=info, rotation=plan, credential_findings=tuple(contents.credential_findings)
        )

    def sweep(self, *, min_age_seconds: float) -> CreatedBackup | None:
        """The scheduled backup: a new one unless the newest is younger than `min_age_seconds`.

        So a worker that restarts does not take a backup on every start, and
        two workers sweeping in the same hour take one between them.
        """
        backups = self.list()
        if backups:
            age = (self.clock() - backups[0].created_at).total_seconds()
            if age < min_age_seconds:
                return None
        return self.create()

    # -- list and rotate -------------------------------------------------------

    def list(self) -> list[BackupInfo]:
        """Every backup in the directory, newest first. Reads headers only; needs no key."""
        if not self.directory.is_dir():
            return []
        found = []
        for path in self.directory.iterdir():
            if parse_backup_file_name(path.name) is None or not path.is_file():
                continue
            try:
                with open(path, "rb") as source:
                    header, _ = read_header(source)
            except (BackupError, OSError):
                header = {}
            found.append(self._info(path, header=header))
        return sorted(found, key=lambda info: (info.created_at, info.name), reverse=True)

    def rotate(self, *, dry_run: bool = False) -> RotationPlan:
        """Delete the backups `plan_rotation` does not keep."""
        backups = {info.name: info.created_at for info in self.list()}
        plan = plan_rotation(backups, keep_daily=self.keep_daily, keep_weekly=self.keep_weekly)
        if not dry_run:
            for name in plan.delete:
                (self.directory / name).unlink(missing_ok=True)
        return plan

    def _info(
        self, path: Path, *, header: Mapping[str, Any], trailer: Mapping[str, Any] | None = None
    ) -> BackupInfo:
        created = parse_backup_file_name(path.name) or datetime.utcfromtimestamp(0)
        return BackupInfo(
            name=path.name,
            path=str(path),
            created_at=created,
            size_bytes=path.stat().st_size,
            alembic_revision=header.get("alembic_revision"),
            row_counts=dict((trailer or {}).get("row_counts") or {}),
        )

    # -- verify and restore ----------------------------------------------------

    def resolve(self, name_or_path: str) -> Path:
        """A backup named by file name (in the directory) or by path."""
        candidate = Path(name_or_path).expanduser()
        if candidate.is_file():
            return candidate
        if name_or_path == "latest":
            backups = self.list()
            if not backups:
                raise BackupError(f"no backups in {self.directory}")
            return Path(backups[0].path)
        in_directory = self.directory / name_or_path
        if in_directory.is_file():
            return in_directory
        raise BackupError(f"no backup '{name_or_path}' (looked in {self.directory})")

    def verify(self, name_or_path: str) -> BackupContents:
        """Decrypt a whole backup, check its counts, and scan it for credential material."""
        return read_backup(self.resolve(name_or_path), self.key(), redactor=self.redactor)

    def restore(
        self,
        name_or_path: str,
        *,
        target_url: str | None = None,
        replace: bool = False,
        safety_backup: bool = True,
    ) -> RestoreReport:
        """Restore a backup into `target_url` (DATABASE_URL by default).

        Replacing a database that has tables first backs it up, unless
        `safety_backup` is off, so a restore of the wrong file can be undone.
        """
        path = self.resolve(name_or_path)
        key = self.key()
        read_backup(path, key)  # the whole file decrypts before anything is dropped
        engine = self._engine(target_url)
        try:
            if replace and safety_backup and public_tables(engine):
                saved = BackupService(
                    target_url or self.database_url,
                    self.directory,
                    lambda: key,
                    keep_daily=self.keep_daily,
                    keep_weekly=self.keep_weekly,
                    clock=self.clock,
                    redactor=self.redactor,
                ).create(rotate=False)
                logger.info("saved the database being replaced as %s", saved.info.name)
            return restore_database(path, engine, key, replace=replace)
        finally:
            engine.dispose()


__all__ = [
    "BackupContents",
    "BackupService",
    "CreatedBackup",
    "EncryptingWriter",
    "RestoreReport",
    "check_backup_dir",
    "decode_backup_key",
    "decrypted_chunks",
    "default_backup_dir",
    "dump_database",
    "generate_backup_key",
    "head_revision",
    "migrate",
    "open_plaintext",
    "read_backup",
    "read_header",
    "restore_database",
]
