"""Artist discography and recent-releases discovery via Deezer and iTunes public APIs."""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Any

import httpx

from app.backup_matcher import normalize_text, normalize_title, split_artists
from app.csv_parser import TrackItem

logger = logging.getLogger(__name__)

DEEZER_BASE = "https://api.deezer.com"
ITUNES_SEARCH_URL = "https://itunes.apple.com/search"
ITUNES_LOOKUP_URL = "https://itunes.apple.com/lookup"


class ArtistFetchError(Exception):
    """Raised when artist discography cannot be fetched."""


def _parse_date(date_str: str) -> date | None:
    s = (date_str or "").strip()[:10]
    if len(s) != 10:
        return None
    try:
        return date.fromisoformat(s)
    except ValueError:
        return None


def _artist_matches(target_name: str, candidate_name: str) -> bool:
    t_norm = normalize_text(target_name)
    c_norm = normalize_text(candidate_name)
    if not t_norm or not c_norm:
        return False
    if t_norm == c_norm:
        return True
    c_parts = {p.lower() for p in split_artists(candidate_name)}
    return t_norm in c_parts


def _deezer_get(client: httpx.Client, path_or_url: str, params: dict | None = None) -> dict[str, Any]:
    url = path_or_url if path_or_url.startswith("http") else f"{DEEZER_BASE}{path_or_url}"
    for attempt in range(3):
        resp = client.get(url, params=params)
        if resp.status_code == 429:
            time.sleep(1.5 * (attempt + 1))
            continue
        resp.raise_for_status()
        data = resp.json()
        err = data.get("error")
        if isinstance(err, dict) and err.get("code") == 4:
            # Deezer Quota limit exceeded -> brief backoff
            time.sleep(1.2 * (attempt + 1))
            continue
        return data
    raise ArtistFetchError("Deezer API rate limit exceeded; please try again shortly.")


def _pick_deezer_artist(client: httpx.Client, artist_name: str) -> dict[str, Any] | None:
    data = _deezer_get(client, "/search/artist", params={"q": artist_name, "limit": 10})
    candidates = data.get("data") or []
    if not candidates:
        return None

    target_norm = normalize_text(artist_name)
    exact = [a for a in candidates if normalize_text(a.get("name", "")) == target_norm]
    if exact:
        exact.sort(key=lambda a: int(a.get("nb_fan") or 0), reverse=True)
        return exact[0]

    # Fallback: title-normalized match (ignores punctuation differences)
    target_title = normalize_title(artist_name)
    close = [a for a in candidates if normalize_title(a.get("name", "")) == target_title]
    if close:
        close.sort(key=lambda a: int(a.get("nb_fan") or 0), reverse=True)
        return close[0]
    return None


def _fetch_deezer_artist_tracks(
    artist_name: str,
    *,
    recent_days: int | None = None,
    max_albums: int = 250,
) -> list[TrackItem]:
    cutoff = (
        (datetime.now(timezone.utc) - timedelta(days=recent_days)).date()
        if recent_days is not None
        else None
    )

    with httpx.Client(timeout=12.0, follow_redirects=True) as client:
        artist = _pick_deezer_artist(client, artist_name)
        if not artist:
            return []

        canonical_artist = str(artist.get("name") or artist_name).strip()
        artist_id = artist["id"]

        albums: list[dict[str, Any]] = []
        next_url: str | None = f"{DEEZER_BASE}/artist/{artist_id}/albums?limit=100"
        while next_url and len(albums) < max_albums:
            page = _deezer_get(client, next_url)
            batch = page.get("data") or []
            if not batch:
                break
            albums.extend(batch)
            next_url = page.get("next")

        if not albums:
            return []

        # Prefer albums/singles/EPs over compilations unless only compilations exist
        non_compile = [a for a in albums if str(a.get("record_type") or "").lower() != "compile"]
        selected_albums = non_compile if non_compile else albums

        if cutoff is not None:
            selected_albums = [
                a
                for a in selected_albums
                if (d := _parse_date(str(a.get("release_date") or ""))) is not None and d >= cutoff
            ]

        results: list[TrackItem] = []
        for alb in selected_albums:
            alb_id = alb.get("id")
            if not alb_id:
                continue
            alb_title = str(alb.get("title") or "").strip()
            rel_date = str(alb.get("release_date") or "").strip()
            cover_url = str(alb.get("cover_xl") or alb.get("cover_big") or "").strip()

            tracks_url: str | None = f"{DEEZER_BASE}/album/{alb_id}/tracks?limit=100"
            while tracks_url:
                tpage = _deezer_get(client, tracks_url)
                tlist = tpage.get("data") or []
                for t in tlist:
                    title = str(t.get("title") or "").strip()
                    if not title:
                        continue
                    contributors = [
                        str(c.get("name") or "").strip()
                        for c in (t.get("contributors") or [])
                        if str(c.get("name") or "").strip()
                    ]
                    if not contributors:
                        art_obj = t.get("artist") or {}
                        aname = str(art_obj.get("name") or canonical_artist).strip()
                        contributors = [aname] if aname else [canonical_artist]

                    artist_joined = ";".join(contributors)
                    if not any(
                        _artist_matches(canonical_artist, c) or _artist_matches(artist_name, c)
                        for c in contributors
                    ):
                        continue

                    tid = str(t.get("id") or "")
                    uri = f"deezer:track:{tid}" if tid else f"deezer:raw:{title}:{artist_joined}"
                    dur_ms = int(t.get("duration") or 0) * 1000
                    isrc = str(t.get("isrc") or "").strip()

                    results.append(
                        TrackItem(
                            row_number=0,
                            track_uri=uri,
                            track_id="",
                            track_name=title,
                            artist_names=artist_joined,
                            album_name=alb_title,
                            release_date=rel_date,
                            duration_ms=dur_ms,
                            isrc=isrc,
                            cover_url=cover_url,
                            raw_row={
                                "Track URI": uri,
                                "Track Name": title,
                                "Artist Name(s)": artist_joined,
                                "Album Name": alb_title,
                                "Release Date": rel_date,
                                "Duration (ms)": str(dur_ms),
                                "ISRC": isrc,
                            },
                        )
                    )
                tracks_url = tpage.get("next")

        return results


def _fetch_itunes_artist_tracks(
    artist_name: str,
    *,
    recent_days: int | None = None,
) -> list[TrackItem]:
    cutoff = (
        (datetime.now(timezone.utc) - timedelta(days=recent_days)).date()
        if recent_days is not None
        else None
    )

    with httpx.Client(timeout=12.0, follow_redirects=True) as client:
        s_resp = client.get(
            ITUNES_SEARCH_URL,
            params={"term": artist_name, "entity": "musicArtist", "limit": 10},
        )
        s_resp.raise_for_status()
        artists = s_resp.json().get("results") or []

        target_norm = normalize_text(artist_name)
        chosen = None
        for a in artists:
            if normalize_text(a.get("artistName", "")) == target_norm:
                chosen = a
                break
        if not chosen and artists:
            for a in artists:
                if normalize_title(a.get("artistName", "")) == normalize_title(artist_name):
                    chosen = a
                    break

        if chosen and chosen.get("artistId"):
            l_resp = client.get(
                ITUNES_LOOKUP_URL,
                params={"id": chosen["artistId"], "entity": "song", "limit": 200},
            )
            l_resp.raise_for_status()
            rows = l_resp.json().get("results") or []
        else:
            r2 = client.get(
                ITUNES_SEARCH_URL,
                params={"term": artist_name, "entity": "song", "limit": 100},
            )
            r2.raise_for_status()
            rows = r2.json().get("results") or []

    results: list[TrackItem] = []
    for r in rows:
        if r.get("wrapperType") != "track" or r.get("kind") != "song":
            continue
        t_artist = str(r.get("artistName") or "").strip()
        if not _artist_matches(artist_name, t_artist):
            continue
        t_name = str(r.get("trackName") or "").strip()
        if not t_name:
            continue

        rel_date = str(r.get("releaseDate") or "")[:10]
        if cutoff is not None:
            d = _parse_date(rel_date)
            if d is None or d < cutoff:
                continue

        tid = str(r.get("trackId") or "")
        uri = f"itunes:track:{tid}" if tid else f"itunes:raw:{t_name}:{t_artist}"
        art_url = str(r.get("artworkUrl100") or "").replace("100x100bb", "600x600bb")
        dur_ms = int(r.get("trackTimeMillis") or 0)
        alb_name = str(r.get("collectionName") or "").strip()

        results.append(
            TrackItem(
                row_number=0,
                track_uri=uri,
                track_id="",
                track_name=t_name,
                artist_names=t_artist,
                album_name=alb_name,
                release_date=rel_date,
                duration_ms=dur_ms,
                isrc="",
                cover_url=art_url,
                raw_row={
                    "Track URI": uri,
                    "Track Name": t_name,
                    "Artist Name(s)": t_artist,
                    "Album Name": alb_name,
                    "Release Date": rel_date,
                    "Duration (ms)": str(dur_ms),
                },
            )
        )

    return results


def _deduplicate_tracks(tracks: list[TrackItem]) -> list[TrackItem]:
    """Deduplicate identical tracks across singles/albums/collaborations."""
    seen: set[tuple[str, str]] = set()
    unique: list[TrackItem] = []

    # Sort newest first so latest/cleanest metadata wins deterministically
    sorted_tracks = sorted(
        tracks,
        key=lambda t: (t.release_date or "0000-00-00", t.album_name),
        reverse=True,
    )
    for t in sorted_tracks:
        t_key = normalize_title(t.track_name, strip_extras=True)
        a_key = normalize_text(t.primary_artist)
        dedup_key = (t_key, a_key)
        if not t_key or dedup_key in seen:
            continue
        seen.add(dedup_key)
        unique.append(t)

    # Assign 1-based row numbers for worker display/logging
    numbered: list[TrackItem] = []
    for idx, t in enumerate(unique, start=1):
        numbered.append(
            TrackItem(
                row_number=idx,
                track_uri=t.track_uri,
                track_id=t.track_id,
                track_name=t.track_name,
                artist_names=t.artist_names,
                album_name=t.album_name,
                release_date=t.release_date,
                duration_ms=t.duration_ms,
                isrc=t.isrc,
                raw_row=t.raw_row,
                cover_url=t.cover_url,
            )
        )
    return numbered


@dataclass
class ArtistDiscoveryResult:
    """Result of fetching tracks for one or more artists."""

    tracks: list[TrackItem]
    artist_errors: list[str]


def fetch_single_artist(
    artist_name: str,
    *,
    recent_days: int | None = None,
) -> list[TrackItem]:
    """Fetch official tracks for one artist via Deezer with iTunes fallback."""
    name = artist_name.strip()
    if not name:
        return []

    deezer_err: Exception | None = None
    try:
        items = _fetch_deezer_artist_tracks(name, recent_days=recent_days)
        if items:
            return items
    except Exception as exc:
        deezer_err = exc
        logger.debug("Deezer fetch failed for %s: %s", name, exc)

    try:
        items = _fetch_itunes_artist_tracks(name, recent_days=recent_days)
        if items:
            return items
    except Exception as exc:
        if deezer_err:
            raise ArtistFetchError(f"{name}: Deezer ({deezer_err}) / iTunes ({exc})") from exc
        raise ArtistFetchError(f"{name}: iTunes ({exc})") from exc

    if deezer_err:
        raise ArtistFetchError(f"{name}: {deezer_err}")
    return []


def fetch_artists_tracks(
    artist_names: list[str],
    *,
    recent_days: int | None = None,
) -> ArtistDiscoveryResult:
    """Fetch and deduplicate tracks across one or more artists."""
    cleaned_names: list[str] = []
    seen_names: set[str] = set()
    for a in artist_names:
        s = a.strip()
        if s and s.lower() not in seen_names:
            seen_names.add(s.lower())
            cleaned_names.append(s)

    if not cleaned_names:
        raise ValueError("حداقل یک نام آرتیست وارد یا انتخاب کنید.")

    all_tracks: list[TrackItem] = []
    errors: list[str] = []

    max_workers = min(4, len(cleaned_names))
    with ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="artist-fetch") as pool:
        future_map = {
            pool.submit(fetch_single_artist, name, recent_days=recent_days): name
            for name in cleaned_names
        }
        for fut, name in future_map.items():
            try:
                all_tracks.extend(fut.result())
            except Exception as exc:
                errors.append(f"{name}: {exc}")

    return ArtistDiscoveryResult(
        tracks=_deduplicate_tracks(all_tracks),
        artist_errors=errors,
    )
