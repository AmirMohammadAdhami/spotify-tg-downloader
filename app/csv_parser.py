"""Spotify CSV parsing and track filtering utilities."""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class TrackItem:
    """Normalized track metadata parsed from a CSV row."""

    row_number: int
    track_uri: str
    track_id: str
    track_name: str
    artist_names: str
    album_name: str
    release_date: str
    duration_ms: int
    isrc: str
    raw_row: dict[str, str]
    cover_url: str = ""

    @property
    def artists_display(self) -> str:
        parts = [p.strip() for p in self.artist_names.replace(";", ",").split(",") if p.strip()]
        return ", ".join(parts) if parts else self.artist_names

    @property
    def primary_artist(self) -> str:
        if ";" in self.artist_names:
            return self.artist_names.split(";", 1)[0].strip()
        if "," in self.artist_names:
            return self.artist_names.split(",", 1)[0].strip()
        return self.artist_names.strip()

    @property
    def duration_seconds(self) -> int:
        return max(0, round(self.duration_ms / 1000))


def _pick_column(row: dict[str, str], candidates: tuple[str, ...]) -> str:
    lower_map = {k.strip().lower(): v for k, v in row.items() if k is not None}
    for name in candidates:
        val = lower_map.get(name.lower())
        if val is not None and str(val).strip() != "":
            return str(val).strip()
    return ""


def _extract_track_id(track_uri: str) -> str:
    if track_uri.startswith("spotify:track:"):
        return track_uri.split(":")[-1].strip()
    if "open.spotify.com/track/" in track_uri:
        part = track_uri.split("open.spotify.com/track/", 1)[-1]
        return part.split("?", 1)[0].split("/", 1)[0].strip()
    return ""


def parse_csv_bytes(data: bytes) -> list[TrackItem]:
    """Parse raw CSV bytes into normalized TrackItem instances."""
    text = data.decode("utf-8-sig", errors="replace")
    return parse_csv_text(text)


def parse_csv_file(path: Path) -> list[TrackItem]:
    """Parse a CSV file from disk."""
    return parse_csv_bytes(path.read_bytes())


def parse_csv_text(text: str) -> list[TrackItem]:
    """Parse CSV string content into TrackItem records."""
    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        raise ValueError("CSV file is empty or missing header row.")

    items: list[TrackItem] = []
    for idx, raw_row in enumerate(reader, start=1):
        cleaned_row = {
            (k.strip() if k else ""): (v.strip() if isinstance(v, str) else "")
            for k, v in raw_row.items()
            if k is not None
        }
        track_name = _pick_column(cleaned_row, ("Track Name", "Title", "Name", "Track"))
        artist_names = _pick_column(
            cleaned_row, ("Artist Name(s)", "Artist Name", "Artists", "Artist")
        )
        if not track_name and not artist_names:
            continue

        track_uri = _pick_column(cleaned_row, ("Track URI", "Spotify URI", "URI", "Track URL"))
        if not track_uri:
            track_uri = f"row:{idx}:{track_name}:{artist_names}"

        album_name = _pick_column(cleaned_row, ("Album Name", "Album"))
        release_date = _pick_column(cleaned_row, ("Release Date", "Year"))
        isrc = _pick_column(cleaned_row, ("ISRC",))
        dur_raw = _pick_column(cleaned_row, ("Duration (ms)", "Duration_ms", "Duration"))
        duration_ms = 0
        if dur_raw:
            try:
                val = int(float(dur_raw))
                # If someone uploaded a CSV with duration in seconds (< 3600), convert heuristically only if column wasn't ms
                if "ms" not in " ".join(cleaned_row.keys()).lower() and val < 3600:
                    duration_ms = val * 1000
                else:
                    duration_ms = val
            except ValueError:
                duration_ms = 0

        items.append(
            TrackItem(
                row_number=idx,
                track_uri=track_uri,
                track_id=_extract_track_id(track_uri),
                track_name=track_name or "Unknown Track",
                artist_names=artist_names or "Unknown Artist",
                album_name=album_name,
                release_date=release_date,
                duration_ms=duration_ms,
                isrc=isrc,
                raw_row=cleaned_row,
            )
        )

    if not items:
        raise ValueError("No valid tracks found in CSV. Expected columns like 'Track Name' and 'Artist Name(s)'.")
    return items


@dataclass
class FilterPreview:
    """Summary of track selection after applying range, search, skip, and limit."""

    total_in_csv: int
    matched_range_search: int
    skipped_already_sent: int
    to_process: list[TrackItem]


def filter_tracks(
    tracks: Iterable[TrackItem],
    *,
    start_row: int | None = None,
    end_row: int | None = None,
    limit: int | None = None,
    search: str = "",
    skip_uris: set[str] | None = None,
) -> FilterPreview:
    """Filter tracks by 1-based CSV row range, search substring, already-sent URIs, and max limit."""
    all_tracks = list(tracks)
    query = search.strip().lower()
    sent_set = skip_uris or set()

    matched: list[TrackItem] = []
    skipped = 0
    pending: list[TrackItem] = []

    for item in all_tracks:
        if start_row is not None and item.row_number < start_row:
            continue
        if end_row is not None and item.row_number > end_row:
            continue
        if query:
            haystack = f"{item.track_name} {item.artist_names} {item.album_name}".lower()
            if query not in haystack:
                continue

        matched.append(item)
        if item.track_uri in sent_set:
            skipped += 1
            continue
        pending.append(item)

    if limit is not None and limit > 0:
        pending = pending[:limit]

    return FilterPreview(
        total_in_csv=len(all_tracks),
        matched_range_search=len(matched),
        skipped_already_sent=skipped,
        to_process=pending,
    )
