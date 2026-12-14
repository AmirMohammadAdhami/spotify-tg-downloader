"""Backup database CSV parsing, artist extraction, and track matching."""

from __future__ import annotations

import csv
import io
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from app.csv_parser import TrackItem, _xlsx_bytes_to_rows

_ARABIC_TO_PERSIAN = str.maketrans({"ي": "ی", "ك": "ک", "ة": "ه", "\u200c": " "})

_EXTRA_PARENS_RE = re.compile(
    r"\s*[\(\[]\s*(?:feat\.?|ft\.?|featuring|with|remaster(?:ed)?|live|acoustic|"
    r"deluxe|radio\s*edit|single\s*version|album\s*version|explicit|clean)[^\)\]]*[\)\]]",
    re.IGNORECASE,
)
_EXTRA_DASH_RE = re.compile(
    r"\s*[-–—]\s*(?:remaster(?:ed)?(?:\s*\d{4})?|single\s*version|album\s*version|"
    r"radio\s*edit|live|acoustic|bonus\s*track|explicit|clean).*$",
    re.IGNORECASE,
)
_FEAT_INLINE_RE = re.compile(r"\s+(?:feat\.?|ft\.?|featuring)\s+.*$", re.IGNORECASE)
_PUNCT_RE = re.compile(r"[^\w\s]", re.UNICODE)


def normalize_text(text: str) -> str:
    """Normalize track or artist text across case, Persian/Arabic chars, and spacing."""
    s = (text or "").translate(_ARABIC_TO_PERSIAN).lower().strip()
    s = re.sub(r"\s+", " ", s)
    return s


def normalize_title(title: str, *, strip_extras: bool = False) -> str:
    """Normalize a track title; optionally strip feat/remaster/version suffixes."""
    s = normalize_text(title)
    if strip_extras:
        s = _EXTRA_PARENS_RE.sub("", s)
        s = _EXTRA_DASH_RE.sub("", s)
        s = _FEAT_INLINE_RE.sub("", s)
    s = _PUNCT_RE.sub(" ", s)
    return re.sub(r"\s+", " ", s).strip()


def split_artists(artist_str: str) -> list[str]:
    """Split semicolon/comma/ampersand/feat-separated artist strings into normalized names."""
    raw = (artist_str or "").translate(_ARABIC_TO_PERSIAN)
    parts = re.split(r"[;,]|(?:\s+(?:feat\.?|ft\.?|featuring|&|x)\s+)", raw, flags=re.IGNORECASE)
    cleaned: list[str] = []
    seen: set[str] = set()
    for p in parts:
        norm = re.sub(r"\s+", " ", p).strip()
        key = norm.lower()
        if norm and key not in seen:
            seen.add(key)
            cleaned.append(norm)
    return cleaned


@dataclass(frozen=True)
class BackupEntry:
    """One track entry loaded from the user's backup database CSV."""

    track_name: str
    artist_names: str


class BackupIndex:
    """Fast lookup index over backup database tracks and unique artists."""

    def __init__(self, entries: list[BackupEntry]) -> None:
        self.entries = entries
        self._title_to_artists: dict[str, list[set[str]]] = {}
        self._stripped_to_artists: dict[str, list[set[str]]] = {}
        self._artist_counts: Counter[str] = Counter()
        self._artist_display: dict[str, str] = {}

        for e in entries:
            artists = split_artists(e.artist_names)
            artist_keys = {a.lower() for a in artists}
            for a in artists:
                low = a.lower()
                self._artist_counts[low] += 1
                self._artist_display.setdefault(low, a)

            t_exact = normalize_title(e.track_name, strip_extras=False)
            t_stripped = normalize_title(e.track_name, strip_extras=True)
            if t_exact:
                self._title_to_artists.setdefault(t_exact, []).append(artist_keys)
            if t_stripped:
                self._stripped_to_artists.setdefault(t_stripped, []).append(artist_keys)

    @property
    def total_tracks(self) -> int:
        return len(self.entries)

    @property
    def unique_artist_count(self) -> int:
        return len(self._artist_counts)

    def contains(self, track_name: str, artist_names: str) -> bool:
        """Return True if a track+artist matches any entry in the backup CSV."""
        cand_artists = {a.lower() for a in split_artists(artist_names)}
        t_exact = normalize_title(track_name, strip_extras=False)
        t_stripped = normalize_title(track_name, strip_extras=True)

        for artist_sets in (
            self._title_to_artists.get(t_exact, []),
            self._stripped_to_artists.get(t_stripped, []),
        ):
            for known_artists in artist_sets:
                if not cand_artists or not known_artists:
                    return True
                if cand_artists & known_artists:
                    return True
        return False

    def contains_item(self, item: TrackItem) -> bool:
        return self.contains(item.track_name, item.artist_names)

    def list_artists(self) -> list[dict]:
        """Return unique individual artists sorted by track count descending, then name."""
        items = [
            {
                "name": self._artist_display[low],
                "track_count": count,
            }
            for low, count in self._artist_counts.items()
        ]
        items.sort(key=lambda x: (-x["track_count"], x["name"].lower()))
        return items


def _pick(row: dict[str, str], keys: tuple[str, ...]) -> str:
    lower_map = {k.strip().lower(): v for k, v in row.items() if k is not None}
    for k in keys:
        v = lower_map.get(k.lower())
        if v is not None and str(v).strip():
            return str(v).strip()
    return ""


def parse_backup_csv_bytes(data: bytes) -> BackupIndex:
    """Parse a backup tracks CSV/XLSX (e.g. Track Name, Artist Name(s)) into a BackupIndex."""
    if data[:4] == b"PK\x03\x04":
        rows_iter = _xlsx_bytes_to_rows(data)
        if not rows_iter:
            raise ValueError("فایل اکسل بکاپ خالی است یا هدر ندارد.")
    else:
        text = data.decode("utf-8-sig", errors="replace")
        reader = csv.DictReader(io.StringIO(text, newline=""))
        if not reader.fieldnames:
            raise ValueError("فایل دیتابیس بکاپ خالی است یا هدر ندارد.")
        rows_iter = reader

    entries: list[BackupEntry] = []
    for row in rows_iter:
        cleaned = {
            (k.strip() if k else ""): (v.strip() if isinstance(v, str) else "")
            for k, v in row.items()
            if k is not None
        }
        track_name = _pick(cleaned, ("Track Name", "Title", "Name", "Track"))
        artist_names = _pick(cleaned, ("Artist Name(s)", "Artist Name", "Artists", "Artist"))
        if not track_name:
            continue
        entries.append(BackupEntry(track_name=track_name, artist_names=artist_names))

    if not entries:
        raise ValueError("هیچ آهنگی در فایل بکاپ یافت نشد. ستون‌های Track Name و Artist Name(s) لازم هستند.")
    return BackupIndex(entries)


def parse_backup_csv_file(path: Path) -> BackupIndex:
    return parse_backup_csv_bytes(path.read_bytes())
