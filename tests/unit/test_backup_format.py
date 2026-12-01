"""The backup file: encrypted, tamper- and truncation-evident, rotated, and scanned for secrets.

Everything here runs without a database. The dump and restore themselves are
in `tests/migrations/test_backup_restore.py`, against PostgreSQL.
"""

import io
import json
import os
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from personalos.domain.backups import (
    BackupDecryptionFailed,
    BackupError,
    BackupKeyMissing,
    KeepReason,
    backup_file_name,
    parse_backup_file_name,
    plan_rotation,
)
from personalos.domain.redaction import Redactor
from personalos.persistence.backups import (
    CHUNK_BYTES,
    END_OF_TABLE,
    MAGIC,
    REPO_ROOT,
    BackupService,
    EncryptingWriter,
    check_backup_dir,
    decode_backup_key,
    decrypted_chunks,
    generate_backup_key,
    read_backup,
)

KEY = decode_backup_key(generate_backup_key())
HEADER = {"format": 1, "cipher": "AES-256-GCM", "created_at": "2026-11-30T12:00:00"}


def encrypt(plaintext: bytes, key: bytes = KEY) -> bytes:
    sink = io.BytesIO()
    writer = EncryptingWriter(sink, key, HEADER)
    for start in range(0, len(plaintext), 100_000):
        writer.write(plaintext[start : start + 100_000])
    writer.close()
    return sink.getvalue()


def decrypt(blob: bytes, key: bytes = KEY) -> bytes:
    return b"".join(decrypted_chunks(io.BytesIO(blob), key))


def chunk_offsets(blob: bytes) -> list[tuple[int, int]]:
    """(start, end) of every length-prefixed chunk after the header."""
    position = blob.index(b"\n", len(MAGIC)) + 1
    offsets = []
    while position < len(blob):
        length = int.from_bytes(blob[position : position + 4], "big")
        offsets.append((position, position + 4 + length))
        position += 4 + length
    return offsets


# Random bytes do not compress, so this spans several chunks.
LARGE = os.urandom(int(CHUNK_BYTES * 2.5))


def test_round_trip_across_several_chunks():
    blob = encrypt(LARGE)
    assert len(chunk_offsets(blob)) >= 3
    assert decrypt(blob) == LARGE


def test_the_contents_are_not_readable_without_the_key():
    secret_text = b"Interview at Acme on Tuesday" * 100
    blob = encrypt(secret_text)
    assert b"Acme" not in blob
    with pytest.raises(BackupDecryptionFailed):
        decrypt(blob, decode_backup_key(generate_backup_key()))


def test_a_truncated_backup_is_refused():
    blob = encrypt(LARGE)
    last_start, _ = chunk_offsets(blob)[-1]
    with pytest.raises(BackupDecryptionFailed, match="truncated"):
        decrypt(blob[:last_start])
    with pytest.raises(BackupDecryptionFailed):
        decrypt(blob[:-10])


def test_reordered_or_altered_chunks_are_refused():
    blob = encrypt(LARGE)
    (a_start, a_end), (b_start, b_end) = chunk_offsets(blob)[:2]
    swapped = blob[:a_start] + blob[b_start:b_end] + blob[a_start:a_end] + blob[b_end:]
    with pytest.raises(BackupDecryptionFailed):
        decrypt(swapped)
    flipped = bytearray(blob)
    flipped[a_start + 10] ^= 1
    with pytest.raises(BackupDecryptionFailed):
        decrypt(bytes(flipped))


def test_an_edited_header_is_refused():
    blob = encrypt(b"rows")
    edited = blob.replace(b"2026-11-30T12:00:00", b"2026-11-30T12:00:01")
    with pytest.raises(BackupDecryptionFailed):
        decrypt(edited)


def test_trailing_data_is_refused():
    with pytest.raises(BackupDecryptionFailed):
        decrypt(encrypt(b"rows") + b"extra")


def test_a_malformed_key_is_refused():
    with pytest.raises(BackupError):
        decode_backup_key("not-base64!")
    with pytest.raises(BackupError):
        decode_backup_key("c2hvcnQ=")


# --- names and rotation -----------------------------------------------------------


def test_file_names_sort_by_time_and_parse_back():
    moment = datetime(2026, 11, 30, 2, 3, 4, 567)
    name = backup_file_name(moment)
    assert name == "personalos-20261130T020304000567Z.pobak"
    assert parse_backup_file_name(name) == moment
    assert parse_backup_file_name("personalos-latest.pobak") is None
    assert parse_backup_file_name(name + ".partial") is None


def _daily(days: int, *, per_day: int = 1, start=datetime(2026, 11, 30, 3)) -> dict:
    backups = {}
    for day in range(days):
        for hour in range(per_day):
            moment = start - timedelta(days=day, hours=hour)
            backups[backup_file_name(moment)] = moment
    return backups


def test_rotation_keeps_n_daily_and_m_weekly():
    backups = _daily(60)
    plan = plan_rotation(backups, keep_daily=7, keep_weekly=4)
    newest_first = sorted(backups, key=backups.get, reverse=True)

    daily = [name for name, why in plan.keep.items() if KeepReason.DAILY in why]
    weekly = [name for name, why in plan.keep.items() if KeepReason.WEEKLY in why]
    assert daily == newest_first[:7]
    assert len(weekly) == 4
    assert len({backups[name].isocalendar()[:2] for name in weekly}) == 4
    assert plan.keep[newest_first[0]] == (KeepReason.LATEST, KeepReason.DAILY, KeepReason.WEEKLY)
    assert set(plan.delete) == set(backups) - set(plan.keep)
    # Applying it again deletes nothing more.
    kept = {name: backups[name] for name in plan.keep}
    assert plan_rotation(kept, keep_daily=7, keep_weekly=4).delete == ()


def test_rotation_keeps_the_newest_of_each_day():
    backups = _daily(3, per_day=4)
    plan = plan_rotation(backups, keep_daily=7, keep_weekly=0)
    assert len(plan.keep) == 3
    for name in plan.keep:
        same_day = [n for n in backups if backups[n].date() == backups[name].date()]
        assert backups[name] == max(backups[n] for n in same_day)


def test_rotation_never_deletes_the_newest_backup():
    backups = _daily(5)
    plan = plan_rotation(backups, keep_daily=0, keep_weekly=0)
    assert list(plan.keep) == [max(backups, key=backups.get)]


# --- the directory, and the scan --------------------------------------------------


def test_backups_inside_the_repository_are_refused():
    with pytest.raises(BackupError, match="inside the repository"):
        check_backup_dir(REPO_ROOT / "backups")
    with pytest.raises(BackupError):
        check_backup_dir(REPO_ROOT)


def write_backup_file(path: Path, tables: dict[str, list[str]], *, key: bytes = KEY) -> None:
    """A backup file with these tables' rows, as `dump_database` would lay it out."""
    with open(path, "wb") as sink:
        writer = EncryptingWriter(sink, key, {**HEADER, "alembic_revision": "rev"})
        for table, rows in tables.items():
            writer.write(json.dumps({"table": table, "columns": ["value"]}).encode() + b"\n")
            for row in rows:
                writer.write(row.encode() + b"\n")
            writer.write(END_OF_TABLE)
        trailer = {
            "trailer": {
                "alembic_revision": "rev",
                "row_counts": {table: len(rows) for table, rows in tables.items()},
            }
        }
        writer.write(json.dumps(trailer).encode() + b"\n")
        writer.close()


def test_the_scan_reports_credential_material_by_table_and_row_only(tmp_path):
    path = tmp_path / backup_file_name(datetime(2026, 11, 30))
    refresh = "1//0gAbCdEfGhIjKlMnOpQrStUvWxYz0123456789"
    write_backup_file(
        path,
        {
            "credentials": ["cred://google/candidate@example.com"],
            "integration_health": ["ok", f"refresh_token={refresh}"],
        },
    )
    contents = read_backup(path, KEY, redactor=Redactor())
    assert contents.credential_findings == [("integration_health", 2)]
    assert refresh not in repr(contents.credential_findings)


def test_a_clean_backup_scans_clean_and_its_counts_are_checked(tmp_path):
    path = tmp_path / backup_file_name(datetime(2026, 11, 30))
    write_backup_file(path, {"credentials": ["cred://google/candidate@example.com"]})
    contents = read_backup(path, KEY, redactor=Redactor())
    assert contents.credential_findings == []
    assert contents.row_counts == {"credentials": 1}


def test_a_known_secret_is_found_even_without_a_pattern(tmp_path):
    path = tmp_path / backup_file_name(datetime(2026, 11, 30))
    write_backup_file(path, {"notes": ["plain-looking-but-registered-value"]})
    redactor = Redactor()
    redactor.register_secret("plain-looking-but-registered-value")
    assert read_backup(path, KEY, redactor=redactor).credential_findings == [("notes", 1)]


def test_listing_needs_no_key_and_rotation_removes_old_files(tmp_path):
    def missing_key():
        raise BackupKeyMissing()

    service = BackupService(
        "postgresql+psycopg2://unused/unused", tmp_path, missing_key, keep_daily=2, keep_weekly=0
    )
    for day in range(4):
        write_backup_file(
            tmp_path / backup_file_name(datetime(2026, 11, 30) - timedelta(days=day)), {"t": []}
        )
    (tmp_path / "unrelated.txt").write_text("not a backup")

    listed = service.list()
    assert [info.created_at.day for info in listed] == [30, 29, 28, 27]
    assert all(info.alembic_revision == "rev" for info in listed)

    plan = service.rotate()
    assert len(plan.delete) == 2
    assert [info.created_at.day for info in service.list()] == [30, 29]
    assert (tmp_path / "unrelated.txt").exists()
    with pytest.raises(BackupKeyMissing):
        service.verify("latest")


def test_the_scheduled_backup_waits_for_the_interval(tmp_path, monkeypatch):
    now = datetime(2026, 11, 30, 12)
    service = BackupService(
        "postgresql+psycopg2://unused/unused", tmp_path, lambda: KEY, clock=lambda: now
    )
    created = []
    monkeypatch.setattr(service, "create", lambda: created.append(1) or "made")
    write_backup_file(tmp_path / backup_file_name(now - timedelta(hours=2)), {"t": []})

    assert service.sweep(min_age_seconds=86400) is None
    assert service.sweep(min_age_seconds=3600) == "made"
    assert created == [1]
