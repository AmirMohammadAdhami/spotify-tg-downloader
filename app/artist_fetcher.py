"""Artist discography and recent-releases discovery via Deezer and iTunes public APIs."""

from __future__ import annotations

import json
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

import httpx

from app.backup_matcher import normalize_text, normalize_title, split_artists
from app.csv_parser import TrackItem

logger = logging.getLogger(__name__)

DEEZER_BASE = "https://api.deezer.com"
ITUNES_SEARCH_URL = "https://itunes.apple.com/search"
ITUNES_LOOKUP_URL = "https://itunes.apple.com/lookup"


class ArtistFetchError(Exception):
    """Raised when artist discography cannot be fetched."""


class _RateLimiter:
    """Thread-safe minimum-interval rate limiter."""

    def __init__(self, min_interval: float) -> None:
        self._min_interval = max(0.0, min_interval)
        self._lock = threading.Lock()
        self._next_allowed = 0.0

    def wait(self, stop_event: threading.Event | None = None) -> bool:
        if self._min_interval <= 0:
            return not (stop_event and stop_event.is_set())
        with self._lock:
            now = time.monotonic()
            if now < self._next_allowed:
                sleep_for = self._next_allowed - now
                self._next_allowed += self._min_interval
            else:
                sleep_for = 0.0
                self._next_allowed = now + self._min_interval
        if sleep_for > 0:
            if stop_event:
                return not stop_event.wait(timeout=sleep_for)
            time.sleep(sleep_for)
        return not (stop_event and stop_event.is_set())


class ArtistIdCache:
    """Thread-safe persistent cache mapping artist name -> Deezer artist ID."""

    def __init__(self, path: Path | None) -> None:
        self._path = path
        self._lock = threading.Lock()
        self._data: dict[str, dict[str, Any]] = {}
        self._dirty = 0
        if path and path.exists():
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    self._data = raw
            except Exception:
                self._data = {}

    def get(self, artist_name: str) -> dict[str, Any] | None:
        key = normalize_text(artist_name)
        if not key:
            return None
        with self._lock:
            entry = self._data.get(key)
            if not entry:
                return None
            # Retry "not_found" entries after 7 days
            if entry.get("not_found"):
                ts = float(entry.get("ts") or 0)
                if time.time() - ts > 7 * 86400:
                    return None
            return dict(entry)

    def set_found(self, artist_name: str, artist_id: int | str, canonical_name: str) -> None:
        key = normalize_text(artist_name)
        if not key:
            return
        with self._lock:
            self._data[key] = {
                "id": artist_id,
                "name": canonical_name,
                "not_found": False,
                "ts": time.time(),
            }
            self._dirty += 1
            if self._dirty >= 40:
                self._flush_locked()

    def set_not_found(self, artist_name: str) -> None:
        key = normalize_text(artist_name)
        if not key:
            return
        with self._lock:
            self._data[key] = {"not_found": True, "ts": time.time()}
            self._dirty += 1
            if self._dirty >= 40:
                self._flush_locked()

    def save(self) -> None:
        with self._lock:
            if self._dirty > 0:
                self._flush_locked()

    def _flush_locked(self) -> None:
        if not self._path:
            self._dirty = 0
            return
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self._data, ensure_ascii=False), encoding="utf-8")
            tmp.replace(self._path)
            self._dirty = 0
        except Exception:
            pass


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


def _deezer_get(
    client: httpx.Client,
    path_or_url: str,
    params: dict | None = None,
    *,
    limiter: _RateLimiter | None = None,
    stop_event: threading.Event | None = None,
) -> dict[str, Any]:
    url = path_or_url if path_or_url.startswith("http") else f"{DEEZER_BASE}{path_or_url}"
    last_err: Exception | None = None
    for attempt in range(5):
        if limiter and not limiter.wait(stop_event):
            raise ArtistFetchError("Stopped by user.")
        if stop_event and stop_event.is_set():
            raise ArtistFetchError("Stopped by user.")

        try:
            resp = client.get(url, params=params)
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            last_err = exc
            wait_s = min(8.0, 1.0 * (attempt + 1))
            if stop_event:
                if stop_event.wait(timeout=wait_s):
                    raise ArtistFetchError("Stopped by user.")
            else:
                time.sleep(wait_s)
            continue

        if resp.status_code in (429, 500, 502, 503, 504):
            wait_s = min(10.0, 1.5 * (attempt + 1))
            if stop_event:
                if stop_event.wait(timeout=wait_s):
                    raise ArtistFetchError("Stopped by user.")
            else:
                time.sleep(wait_s)
            continue
        resp.raise_for_status()
        data = resp.json()
        err = data.get("error")
        if isinstance(err, dict):
            if err.get("code") == 4:
                # Deezer Quota limit exceeded -> backoff
                wait_s = min(10.0, 1.5 * (attempt + 1))
                if stop_event:
                    if stop_event.wait(timeout=wait_s):
                        raise ArtistFetchError("Stopped by user.")
                else:
                    time.sleep(wait_s)
                continue
            raise ArtistFetchError(str(err.get("message") or f"Deezer API error {err.get('code')}"))
        return data
    if last_err is not None:
        raise ArtistFetchError(f"Deezer network error: {last_err}") from last_err
    raise ArtistFetchError("Deezer API rate limit exceeded; please try again shortly.")


def _pick_deezer_artist(
    client: httpx.Client,
    artist_name: str,
    *,
    limiter: _RateLimiter | None = None,
    stop_event: threading.Event | None = None,
) -> dict[str, Any] | None:
    data = _deezer_get(
        client,
        "/search/artist",
        params={"q": artist_name, "limit": 10},
        limiter=limiter,
        stop_event=stop_event,
    )
    candidates = data.get("data") or []
    if not candidates:
        return None

    target_norm = normalize_text(artist_name)
    exact = [a for a in candidates if normalize_text(a.get("name", "")) == target_norm]
    if exact:
        exact.sort(key=lambda a: int(a.get("nb_fan") or 0), reverse=True)
        return exact[0]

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
    client: httpx.Client | None = None,
    limiter: _RateLimiter | None = None,
    id_cache: ArtistIdCache | None = None,
    stop_event: threading.Event | None = None,
) -> tuple[bool, list[TrackItem]]:
    """Return (artist_found_on_deezer, tracks)."""
    cutoff = (
        (datetime.now(timezone.utc) - timedelta(days=recent_days)).date()
        if recent_days is not None
        else None
    )

    own_client = client is None
    cli = client or httpx.Client(timeout=12.0, follow_redirects=True)
    try:
        cached = id_cache.get(artist_name) if id_cache else None
        if cached is not None:
            if cached.get("not_found"):
                return False, []
            artist_id = cached["id"]
            canonical_artist = str(cached.get("name") or artist_name).strip()
        else:
            artist = _pick_deezer_artist(cli, artist_name, limiter=limiter, stop_event=stop_event)
            if not artist:
                if id_cache:
                    id_cache.set_not_found(artist_name)
                return False, []
            canonical_artist = str(artist.get("name") or artist_name).strip()
            artist_id = artist["id"]
            if id_cache:
                id_cache.set_found(artist_name, artist_id, canonical_artist)

        page_limit = 25 if cutoff is not None else 100
        albums: list[dict[str, Any]] = []
        next_url: str | None = f"{DEEZER_BASE}/artist/{artist_id}/albums?limit={page_limit}"
        while next_url and len(albums) < max_albums:
            page = _deezer_get(cli, next_url, limiter=limiter, stop_event=stop_event)
            batch = page.get("data") or []
            if not batch:
                break
            albums.extend(batch)
            # Deezer returns albums newest-first; stop early if we already passed cutoff
            if cutoff is not None:
                dates = [_parse_date(str(a.get("release_date") or "")) for a in batch]
                valid_dates = [d for d in dates if d is not None]
                if valid_dates and min(valid_dates) < cutoff:
                    break
            next_url = page.get("next")

        if not albums:
            return True, []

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
            if stop_event and stop_event.is_set():
                break
            alb_id = alb.get("id")
            if not alb_id:
                continue
            alb_title = str(alb.get("title") or "").strip()
            rel_date = str(alb.get("release_date") or "").strip()
            cover_url = str(alb.get("cover_xl") or alb.get("cover_big") or "").strip()

            tracks_url: str | None = f"{DEEZER_BASE}/album/{alb_id}/tracks?limit=100"
            while tracks_url:
                tpage = _deezer_get(cli, tracks_url, limiter=limiter, stop_event=stop_event)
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

        return True, results
    finally:
        if own_client:
            cli.close()


def _fetch_itunes_artist_tracks(
    artist_name: str,
    *,
    recent_days: int | None = None,
    client: httpx.Client | None = None,
    limiter: _RateLimiter | None = None,
    stop_event: threading.Event | None = None,
) -> list[TrackItem]:
    cutoff = (
        (datetime.now(timezone.utc) - timedelta(days=recent_days)).date()
        if recent_days is not None
        else None
    )

    own_client = client is None
    cli = client or httpx.Client(timeout=12.0, follow_redirects=True)
    try:
        if limiter and not limiter.wait(stop_event):
            return []
        s_resp = cli.get(
            ITUNES_SEARCH_URL,
            params={"term": artist_name, "entity": "musicArtist", "limit": 10},
        )
        if s_resp.status_code in (403, 429):
            raise ArtistFetchError("iTunes rate limit exceeded")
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

        if limiter and not limiter.wait(stop_event):
            return []
        if chosen and chosen.get("artistId"):
            l_resp = cli.get(
                ITUNES_LOOKUP_URL,
                params={"id": chosen["artistId"], "entity": "song", "limit": 200},
            )
            if l_resp.status_code in (403, 429):
                raise ArtistFetchError("iTunes rate limit exceeded")
            l_resp.raise_for_status()
            rows = l_resp.json().get("results") or []
        else:
            r2 = cli.get(
                ITUNES_SEARCH_URL,
                params={"term": artist_name, "entity": "song", "limit": 100},
            )
            if r2.status_code in (403, 429):
                raise ArtistFetchError("iTunes rate limit exceeded")
            r2.raise_for_status()
            rows = r2.json().get("results") or []
    finally:
        if own_client:
            cli.close()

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
    client: httpx.Client | None = None,
    deezer_limiter: _RateLimiter | None = None,
    itunes_limiter: _RateLimiter | None = None,
    id_cache: ArtistIdCache | None = None,
    stop_event: threading.Event | None = None,
    fallback_on_deezer_error: bool = True,
) -> list[TrackItem]:
    """Fetch official tracks for one artist via Deezer with iTunes fallback when absent."""
    name = artist_name.strip()
    if not name:
        return []

    deezer_err: Exception | None = None
    try:
        found_on_deezer, items = _fetch_deezer_artist_tracks(
            name,
            recent_days=recent_days,
            client=client,
            limiter=deezer_limiter,
            id_cache=id_cache,
            stop_event=stop_event,
        )
        if found_on_deezer:
            return items
    except Exception as exc:
        deezer_err = exc
        logger.debug("Deezer fetch failed for %s: %s", name, exc)

    if stop_event and stop_event.is_set():
        raise ArtistFetchError("Stopped by user.")

    # Fall back to iTunes when absent on Deezer, or on Deezer error for small batches
    if deezer_err is None or fallback_on_deezer_error:
        try:
            items = _fetch_itunes_artist_tracks(
                name,
                recent_days=recent_days,
                client=client,
                limiter=itunes_limiter,
                stop_event=stop_event,
            )
            if items:
                return items
        except Exception as exc:
            if deezer_err is not None:
                raise ArtistFetchError(f"{name}: Deezer ({deezer_err}); iTunes ({exc})") from exc
            raise ArtistFetchError(f"{name}: iTunes ({exc})") from exc
        if deezer_err is None:
            return []

    raise ArtistFetchError(f"{name}: {deezer_err}")


def fetch_artists_tracks(
    artist_names: list[str],
    *,
    recent_days: int | None = None,
    cache_path: Path | None = None,
    stop_event: threading.Event | None = None,
    on_progress: Callable[[int, int, str, int], None] | None = None,
) -> ArtistDiscoveryResult:
    """Fetch and deduplicate tracks across 1 to 2000+ artists with pooling & rate limiting."""
    cleaned_names: list[str] = []
    seen_names: set[str] = set()
    for a in artist_names:
        s = a.strip()
        if s and s.lower() not in seen_names:
            seen_names.add(s.lower())
            cleaned_names.append(s)

    if not cleaned_names:
        raise ValueError("حداقل یک نام آرتیست وارد یا انتخاب کنید.")

    total = len(cleaned_names)
    all_tracks: list[TrackItem] = []
    errors: list[str] = []
    id_cache = ArtistIdCache(cache_path)

    # Always rate-limit (~8 req/s on Deezer, under 50 req/5s) even for 1-5 artists,
    # because full discography scans fire many album-track requests in parallel.
    deezer_limiter = _RateLimiter(0.12)
    itunes_limiter = _RateLimiter(2.0)
    max_workers = min(4, total)
    fallback_on_error = total <= 10

    limits = httpx.Limits(max_connections=12, max_keepalive_connections=10)
    with httpx.Client(timeout=12.0, follow_redirects=True, limits=limits) as shared_client:
        try:
            with ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="artist-fetch") as pool:
                future_map = {}
                for name in cleaned_names:
                    if stop_event and stop_event.is_set():
                        break
                    fut = pool.submit(
                        fetch_single_artist,
                        name,
                        recent_days=recent_days,
                        client=shared_client,
                        deezer_limiter=deezer_limiter,
                        itunes_limiter=itunes_limiter,
                        id_cache=id_cache,
                        stop_event=stop_event,
                        fallback_on_deezer_error=fallback_on_error,
                    )
                    future_map[fut] = name

                done_count = 0
                for fut in as_completed(future_map):
                    name = future_map[fut]
                    done_count += 1
                    try:
                        items = fut.result()
                        all_tracks.extend(items)
                    except Exception as exc:
                        if not (stop_event and stop_event.is_set()):
                            errors.append(f"{name}: {exc}")
                    if on_progress:
                        on_progress(done_count, total, name, len(all_tracks))
        finally:
            id_cache.save()

    return ArtistDiscoveryResult(
        tracks=_deduplicate_tracks(all_tracks),
        artist_errors=errors,
    )
