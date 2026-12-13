"""SQLite state persistence for processed tracks, failed tracks, and runtime logs."""

from __future__ import annotations

import csv
import io
import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

from app.backup_matcher import BackupEntry, BackupIndex
from app.csv_parser import TrackItem


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


class StateDB:
    """Thread-safe SQLite repository for track progress and live logs."""

    MAX_LOGS = 2000

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS track_status (
                    track_uri TEXT PRIMARY KEY,
                    row_number INTEGER NOT NULL,
                    track_name TEXT NOT NULL,
                    artist_names TEXT NOT NULL,
                    album_name TEXT NOT NULL DEFAULT '',
                    release_date TEXT NOT NULL DEFAULT '',
                    duration_ms INTEGER NOT NULL DEFAULT 0,
                    isrc TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL,
                    target_channel TEXT NOT NULL DEFAULT '',
                    file_size_bytes INTEGER NOT NULL DEFAULT 0,
                    error_message TEXT NOT NULL DEFAULT '',
                    attempts INTEGER NOT NULL DEFAULT 1,
                    raw_row_json TEXT NOT NULL DEFAULT '{}',
                    updated_at TEXT NOT NULL
                );
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS app_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    level TEXT NOT NULL,
                    message TEXT NOT NULL
                );
                """
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def get_sent_uris(self) -> set[str]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT track_uri FROM track_status WHERE status = 'sent'"
            ).fetchall()
            return {r["track_uri"] for r in rows}

    def get_sent_backup_index(self) -> BackupIndex:
        """Build a normalized title+artist index of tracks already sent by this bot."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT track_name, artist_names FROM track_status WHERE status = 'sent'"
            ).fetchall()
        return BackupIndex(
            [BackupEntry(track_name=r["track_name"], artist_names=r["artist_names"]) for r in rows]
        )

    def mark_sent(
        self,
        item: TrackItem,
        *,
        target_channel: str,
        file_size_bytes: int,
    ) -> None:
        now = _utc_now_iso()
        raw_json = json.dumps(item.raw_row, ensure_ascii=False)
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO track_status (
                    track_uri, row_number, track_name, artist_names, album_name,
                    release_date, duration_ms, isrc, status, target_channel,
                    file_size_bytes, error_message, attempts, raw_row_json, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'sent', ?, ?, '', 1, ?, ?)
                ON CONFLICT(track_uri) DO UPDATE SET
                    row_number = excluded.row_number,
                    track_name = excluded.track_name,
                    artist_names = excluded.artist_names,
                    album_name = excluded.album_name,
                    release_date = excluded.release_date,
                    duration_ms = excluded.duration_ms,
                    isrc = excluded.isrc,
                    status = 'sent',
                    target_channel = excluded.target_channel,
                    file_size_bytes = excluded.file_size_bytes,
                    error_message = '',
                    attempts = track_status.attempts + 1,
                    raw_row_json = excluded.raw_row_json,
                    updated_at = excluded.updated_at;
                """,
                (
                    item.track_uri,
                    item.row_number,
                    item.track_name,
                    item.artist_names,
                    item.album_name,
                    item.release_date,
                    item.duration_ms,
                    item.isrc,
                    target_channel,
                    file_size_bytes,
                    raw_json,
                    now,
                ),
            )
            self._conn.commit()

    def mark_failed(self, item: TrackItem, *, error_message: str) -> None:
        now = _utc_now_iso()
        raw_json = json.dumps(item.raw_row, ensure_ascii=False)
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO track_status (
                    track_uri, row_number, track_name, artist_names, album_name,
                    release_date, duration_ms, isrc, status, target_channel,
                    file_size_bytes, error_message, attempts, raw_row_json, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'failed', '', 0, ?, 1, ?, ?)
                ON CONFLICT(track_uri) DO UPDATE SET
                    row_number = excluded.row_number,
                    track_name = excluded.track_name,
                    artist_names = excluded.artist_names,
                    album_name = excluded.album_name,
                    release_date = excluded.release_date,
                    duration_ms = excluded.duration_ms,
                    isrc = excluded.isrc,
                    status = 'failed',
                    target_channel = '',
                    file_size_bytes = 0,
                    error_message = excluded.error_message,
                    attempts = track_status.attempts + 1,
                    raw_row_json = excluded.raw_row_json,
                    updated_at = excluded.updated_at;
                """,
                (
                    item.track_uri,
                    item.row_number,
                    item.track_name,
                    item.artist_names,
                    item.album_name,
                    item.release_date,
                    item.duration_ms,
                    item.isrc,
                    error_message[:1000],
                    raw_json,
                    now,
                ),
            )
            self._conn.commit()

    def get_summary_counts(self) -> dict[str, int]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT status, target_channel, COUNT(*) AS cnt
                FROM track_status
                GROUP BY status, target_channel
                """
            ).fetchall()
            sent_main = 0
            sent_large = 0
            failed = 0
            for r in rows:
                if r["status"] == "sent":
                    if r["target_channel"] == "large":
                        sent_large += r["cnt"]
                    else:
                        sent_main += r["cnt"]
                elif r["status"] == "failed":
                    failed += r["cnt"]
            return {
                "sent_total": sent_main + sent_large,
                "sent_main": sent_main,
                "sent_large": sent_large,
                "failed_total": failed,
            }

    def get_failed_tracks(self, limit: int = 200) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT track_uri, row_number, track_name, artist_names, album_name,
                       release_date, duration_ms, isrc, error_message, attempts,
                       raw_row_json, updated_at
                FROM track_status
                WHERE status = 'failed'
                ORDER BY updated_at DESC, row_number ASC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_failed_track_items(self) -> list[TrackItem]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT track_uri, row_number, track_name, artist_names, album_name,
                       release_date, duration_ms, isrc, raw_row_json
                FROM track_status
                WHERE status = 'failed'
                ORDER BY row_number ASC
                """
            ).fetchall()

        items: list[TrackItem] = []
        for r in rows:
            try:
                raw_row = json.loads(r["raw_row_json"] or "{}")
            except json.JSONDecodeError:
                raw_row = {}
            track_uri = r["track_uri"]
            track_id = track_uri.split(":")[-1] if track_uri.startswith("spotify:track:") else ""
            items.append(
                TrackItem(
                    row_number=r["row_number"],
                    track_uri=track_uri,
                    track_id=track_id,
                    track_name=r["track_name"],
                    artist_names=r["artist_names"],
                    album_name=r["album_name"],
                    release_date=r["release_date"],
                    duration_ms=r["duration_ms"],
                    isrc=r["isrc"],
                    raw_row=raw_row,
                )
            )
        return items

    def export_failed_csv(self) -> bytes:
        rows = self.get_failed_tracks(limit=100000)
        buf = io.StringIO()
        if not rows:
            writer = csv.writer(buf)
            writer.writerow(
                ["Row Number", "Track URI", "Track Name", "Artist Name(s)", "Error Reason", "Attempts", "Updated At"]
            )
            return buf.getvalue().encode("utf-8-sig")

        # Collect union of original CSV columns if available
        extra_cols: list[str] = []
        seen_cols: set[str] = set()
        parsed_raws: list[dict[str, str]] = []
        for r in rows:
            try:
                raw = json.loads(r.get("raw_row_json") or "{}")
            except json.JSONDecodeError:
                raw = {}
            parsed_raws.append(raw)
            for k in raw.keys():
                if k and k not in seen_cols:
                    seen_cols.add(k)
                    extra_cols.append(k)

        if extra_cols:
            fieldnames = ["Row Number", *extra_cols, "Error Reason", "Attempts", "Updated At"]
        else:
            fieldnames = [
                "Row Number",
                "Track URI",
                "Track Name",
                "Artist Name(s)",
                "Album Name",
                "Release Date",
                "Duration (ms)",
                "ISRC",
                "Error Reason",
                "Attempts",
                "Updated At",
            ]

        writer = csv.DictWriter(buf, fieldnames=fieldnames)
        writer.writeheader()
        for r, raw in zip(rows, parsed_raws):
            out = {
                "Row Number": r["row_number"],
                "Error Reason": r["error_message"],
                "Attempts": r["attempts"],
                "Updated At": r["updated_at"],
            }
            if extra_cols:
                for k in extra_cols:
                    out[k] = raw.get(k, "")
            else:
                out.update(
                    {
                        "Track URI": r["track_uri"],
                        "Track Name": r["track_name"],
                        "Artist Name(s)": r["artist_names"],
                        "Album Name": r["album_name"],
                        "Release Date": r["release_date"],
                        "Duration (ms)": r["duration_ms"],
                        "ISRC": r["isrc"],
                    }
                )
            writer.writerow(out)

        return buf.getvalue().encode("utf-8-sig")

    def add_log(self, level: str, message: str) -> dict:
        ts = _utc_now_iso()
        lvl = level.upper()
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO app_logs (timestamp, level, message) VALUES (?, ?, ?)",
                (ts, lvl, message),
            )
            log_id = cur.lastrowid
            # Keep table bounded
            self._conn.execute(
                """
                DELETE FROM app_logs
                WHERE id <= (SELECT COALESCE(MAX(id), 0) - ? FROM app_logs)
                """,
                (self.MAX_LOGS,),
            )
            self._conn.commit()
        return {"id": log_id, "timestamp": ts, "level": lvl, "message": message}

    def get_logs(self, limit: int = 200) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, timestamp, level, message FROM app_logs ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [dict(r) for r in reversed(rows)]

    def clear_logs(self) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM app_logs")
            self._conn.commit()

    def reset_failed(self) -> int:
        with self._lock:
            cur = self._conn.execute("DELETE FROM track_status WHERE status = 'failed'")
            self._conn.commit()
            return cur.rowcount

    def reset_all(self) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM track_status")
            self._conn.execute("DELETE FROM app_logs")
            self._conn.commit()
