"""Audio search, download, MP3 conversion, cover art fetching, and ID3 tagging."""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import yt_dlp
from mutagen.id3 import APIC, ID3, TALB, TDRC, TIT2, TPE1, TSRC, error as ID3Error
from mutagen.mp3 import MP3
from mutagen.mp4 import MP4, MP4Cover
from PIL import Image

from app.csv_parser import TrackItem, find_blocked_keyword

logger = logging.getLogger(__name__)

# Safely below Telegram Bot API's 50 MB upload cap (50,000,000 bytes / 52,428,800 bytes)
TELEGRAM_MAX_BYTES = 47 * 1024 * 1024

PENALTY_KEYWORDS = (
    "cover",
    "karaoke",
    "instrumental",
    "slowed",
    "reverb",
    "nightcore",
    "8d audio",
    "8d ",
    "reaction",
    "tutorial",
    "lesson",
    "live",
    "acoustic",
    "sped up",
    "teaser",
    "trailer",
)

REJECT_TITLE_MIX_RE = re.compile(
    r"\b(?:mix|mixed|remix|remixed|remixes|megamix|mashup|medley)\b",
    re.IGNORECASE,
)


class DownloadError(Exception):
    """Raised when a track cannot be searched, downloaded, or prepared."""


@dataclass
class DownloadedAudio:
    """Prepared audio (M4A or MP3) and optional Telegram thumbnail stored in a per-track temp dir."""

    work_dir: Path
    mp3_path: Path
    thumbnail_path: Path | None
    file_size_bytes: int
    duration_seconds: int
    source_url: str
    matched_title: str
    mime_type: str = "audio/mpeg"
    file_ext: str = ".mp3"

    def cleanup(self) -> None:
        shutil.rmtree(self.work_dir, ignore_errors=True)


def _clean_query_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace(";", " ").strip())


def _strip_parentheticals(text: str) -> str:
    cleaned = re.sub(r"\s*[\(\[].*?[\)\]]", "", text)
    return re.sub(r"\s+", " ", cleaned).strip()


def _score_candidate(
    entry: dict[str, Any],
    item: TrackItem,
    blocked_keywords: list[str] | None = None,
) -> float | None:
    """Score a yt-dlp search result entry against Spotify track metadata."""
    if not entry:
        return None

    title = str(entry.get("title") or "").strip()
    if not title:
        return None
    title_lower = title.lower()
    channel = str(entry.get("channel") or entry.get("uploader") or "").lower()

    target_sec = item.duration_ms / 1000.0 if item.duration_ms > 0 else 0.0
    cand_dur = entry.get("duration")

    score = 0.0
    if isinstance(cand_dur, (int, float)) and cand_dur > 0:
        # Reject long mixes / podcasts / full albums when track has normal length
        if target_sec > 0:
            max_allowed = max(target_sec * 2.2, target_sec + 180.0)
            if cand_dur > max_allowed or cand_dur < max(15.0, target_sec * 0.35):
                return None
            diff = abs(cand_dur - target_sec)
            score -= diff * 1.2
            if diff <= 5:
                score += 60
            elif diff <= 15:
                score += 35
            elif diff <= 30:
                score += 15
            elif diff > 90:
                score -= 40
        else:
            if cand_dur > 45 * 60:
                return None

    track_lower = item.track_name.lower()
    album_lower = item.album_name.lower()
    primary_artist_lower = item.primary_artist.lower()
    expected_context = f"{track_lower} {album_lower}"

    # Hard-reject titles matching user's blocked keywords (or default mix/remix list)
    # unless the expected track/album itself explicitly contains that keyword.
    if blocked_keywords is not None:
        if find_blocked_keyword(title, blocked_keywords) and not find_blocked_keyword(
            expected_context, blocked_keywords
        ):
            return None
    elif REJECT_TITLE_MIX_RE.search(title_lower) and not REJECT_TITLE_MIX_RE.search(expected_context):
        return None

    if track_lower and track_lower in title_lower:
        score += 15
    if primary_artist_lower and (primary_artist_lower in title_lower or primary_artist_lower in channel):
        score += 15
    if "- topic" in channel or "official" in channel:
        score += 18
    if "official audio" in title_lower or "lyrics" in title_lower:
        score += 6

    for kw in PENALTY_KEYWORDS:
        if kw in title_lower and kw not in expected_context:
            score -= 35

    return score


def _pick_best_candidate(
    entries: list[dict[str, Any]],
    item: TrackItem,
    blocked_keywords: list[str] | None = None,
) -> dict[str, Any] | None:
    best_entry: dict[str, Any] | None = None
    best_score = float("-inf")
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        sc = _score_candidate(entry, item, blocked_keywords=blocked_keywords)
        if sc is not None and sc > best_score:
            best_score = sc
            best_entry = entry
    return best_entry


def _apply_pot_provider_opts(ydl_opts: dict[str, Any]) -> dict[str, Any]:
    """Attach bgutil HTTP PO Token provider URL when configured (e.g., inside Docker Compose)."""
    pot_url = os.environ.get("POT_PROVIDER_URL", "").strip()
    if pot_url:
        extractor_args = dict(ydl_opts.get("extractor_args") or {})
        extractor_args["youtubepot-bgutilhttp"] = {"base_url": [pot_url]}
        ydl_opts["extractor_args"] = extractor_args
    return ydl_opts


def _search_youtube(
    item: TrackItem,
    cookies_path: Path | None,
    blocked_keywords: list[str] | None = None,
) -> dict[str, Any]:
    """Search YouTube via yt-dlp without downloading and pick best candidate."""
    artists_clean = _clean_query_text(item.artist_names)
    primary_artist = item.primary_artist
    queries = [f"ytsearch3:{artists_clean} - {item.track_name}"]

    fallback_name = _strip_parentheticals(item.track_name)
    if primary_artist and fallback_name:
        q2 = f"ytsearch3:{primary_artist} {fallback_name} audio"
        if q2 not in queries:
            queries.append(q2)

    ydl_opts: dict[str, Any] = _apply_pot_provider_opts(
        {
            "quiet": True,
            "no_warnings": True,
            "extract_flat": "in_playlist",
            "skip_download": True,
            "noplaylist": True,
            "socket_timeout": 25,
            "sleep_requests": 0.25,
        }
    )
    if cookies_path and cookies_path.exists():
        ydl_opts["cookiefile"] = str(cookies_path)

    last_error = ""
    for query in queries:
        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(query, download=False)
            entries = (info or {}).get("entries") or []
            best = _pick_best_candidate(list(entries), item, blocked_keywords=blocked_keywords)
            if best:
                return best
        except Exception as exc:
            last_error = str(exc)
            logger.debug("Search query failed (%s): %s", query, exc)

    if last_error:
        raise DownloadError(f"YouTube search error: {last_error}")
    raise DownloadError("No matching audio found on YouTube.")


def _fetch_cover_from_url(url: str, dest_path: Path) -> bool:
    """Best-effort download of an image URL (e.g. Deezer/iTunes cover art)."""
    if not url:
        return False
    try:
        with httpx.Client(timeout=8.0, follow_redirects=True) as client:
            resp = client.get(url)
            if resp.status_code == 200 and resp.content:
                dest_path.write_bytes(resp.content)
                return True
    except Exception:
        return False
    return False


def _fetch_spotify_cover(track_id: str, dest_path: Path) -> bool:
    """Best-effort fetch of official square cover art via Spotify's public oEmbed API."""
    if not track_id:
        return False
    oembed_url = f"https://open.spotify.com/oembed?url=https://open.spotify.com/track/{track_id}"
    try:
        with httpx.Client(timeout=6.0, follow_redirects=True) as client:
            resp = client.get(oembed_url)
            if resp.status_code != 200:
                return False
            thumb_url = resp.json().get("thumbnail_url")
            if not thumb_url:
                return False
            img_resp = client.get(thumb_url)
            if img_resp.status_code != 200 or not img_resp.content:
                return False
            dest_path.write_bytes(img_resp.content)
            return True
    except Exception:
        return False


def _prepare_cover_images(
    raw_cover_path: Path | None, work_dir: Path
) -> tuple[Path | None, Path | None]:
    """Convert raw cover art into embedded JPEG and <=320px Telegram thumbnail JPEG."""
    if not raw_cover_path or not raw_cover_path.exists():
        return None, None

    cover_jpg = work_dir / "cover_full.jpg"
    tg_thumb_jpg = work_dir / "tg_thumb.jpg"

    try:
        with Image.open(raw_cover_path) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size
            # Center-crop to square if image is 16:9 YouTube thumbnail
            if w != h:
                side = min(w, h)
                left = (w - side) // 2
                top = (h - side) // 2
                rgb = rgb.crop((left, top, left + side, top + side))

            full_img = rgb.copy()
            full_img.thumbnail((640, 640), Image.Resampling.LANCZOS)
            full_img.save(cover_jpg, format="JPEG", quality=90, optimize=True)

            thumb_img = rgb.copy()
            thumb_img.thumbnail((320, 320), Image.Resampling.LANCZOS)
            quality = 85
            thumb_img.save(tg_thumb_jpg, format="JPEG", quality=quality, optimize=True)
            # Telegram requires thumbnail <= 200 KB
            while tg_thumb_jpg.stat().st_size > 190 * 1024 and quality > 40:
                quality -= 15
                thumb_img.save(tg_thumb_jpg, format="JPEG", quality=quality, optimize=True)

        return cover_jpg, tg_thumb_jpg
    except Exception:
        return None, None


def _tag_mp3(mp3_path: Path, item: TrackItem, cover_jpg: Path | None) -> int:
    """Apply ID3 metadata and embedded cover art to MP3 file; return duration in seconds."""
    try:
        audio = MP3(str(mp3_path), ID3=ID3)
    except Exception:
        audio = MP3(str(mp3_path))

    try:
        audio.add_tags()
    except ID3Error:
        pass

    assert audio.tags is not None
    audio.tags.delall("TIT2")
    audio.tags.delall("TPE1")
    audio.tags.delall("TALB")
    audio.tags.delall("TDRC")
    audio.tags.delall("TSRC")
    audio.tags.delall("APIC")

    audio.tags.add(TIT2(encoding=3, text=item.track_name))
    audio.tags.add(TPE1(encoding=3, text=item.artists_display))
    if item.album_name:
        audio.tags.add(TALB(encoding=3, text=item.album_name))
    if item.release_date:
        audio.tags.add(TDRC(encoding=3, text=item.release_date[:10]))
    if item.isrc:
        audio.tags.add(TSRC(encoding=3, text=item.isrc))
    if cover_jpg and cover_jpg.exists():
        audio.tags.add(
            APIC(
                encoding=3,
                mime="image/jpeg",
                type=3,
                desc="Cover",
                data=cover_jpg.read_bytes(),
            )
        )

    audio.save(v2_version=3)
    info_len = getattr(audio.info, "length", 0) or 0
    return max(item.duration_seconds, round(info_len))


def _tag_m4a(m4a_path: Path, item: TrackItem, cover_jpg: Path | None) -> int:
    """Apply MP4/iTunes metadata tags and embedded cover art to M4A file."""
    audio = MP4(str(m4a_path))
    if audio.tags is None:
        audio.add_tags()
    assert audio.tags is not None

    audio.tags["\xa9nam"] = [item.track_name]
    audio.tags["\xa9ART"] = [item.artists_display]
    if item.album_name:
        audio.tags["\xa9alb"] = [item.album_name]
    if item.release_date:
        audio.tags["\xa9day"] = [item.release_date[:10]]
    if cover_jpg and cover_jpg.exists():
        audio.tags["covr"] = [MP4Cover(cover_jpg.read_bytes(), imageformat=MP4Cover.FORMAT_JPEG)]

    audio.save()
    info_len = getattr(audio.info, "length", 0) or 0
    return max(item.duration_seconds, round(info_len))


def _transcode_to_m4a(src: Path, dst: Path, bitrate_kbps: int = 192) -> None:
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(src),
        "-vn",
        "-codec:a",
        "aac",
        "-b:a",
        f"{bitrate_kbps}k",
        "-movflags",
        "+faststart",
        str(dst),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if res.returncode != 0 or not dst.exists():
        raise DownloadError(f"ffmpeg m4a convert failed: {res.stderr[-300:]}")


def _reencode_mp3(src: Path, dst: Path, bitrate_kbps: int) -> None:
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(src),
        "-vn",
        "-codec:a",
        "libmp3lame",
        "-b:a",
        f"{bitrate_kbps}k",
        str(dst),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if res.returncode != 0 or not dst.exists():
        raise DownloadError(f"ffmpeg re-encode failed: {res.stderr[-300:]}")


def download_and_prepare_track(
    item: TrackItem,
    *,
    temp_root: Path,
    bitrate: str = "m4a",
    cookies_path: Path | None = None,
    blocked_keywords: list[str] | None = None,
) -> DownloadedAudio:
    """Search, download (direct M4A or converted MP3), tag, and prepare a track for Telegram upload."""
    work_dir = temp_root / f"trk_{item.row_number}_{uuid.uuid4().hex[:8]}"
    work_dir.mkdir(parents=True, exist_ok=True)
    is_m4a_mode = str(bitrate).strip().lower() == "m4a"

    try:
        # Copy cookies per step so yt-dlp's save_cookies() never mutates or truncates the master cookies.txt
        search_cookies: Path | None = None
        dl_cookies: Path | None = None
        if cookies_path and cookies_path.exists():
            search_cookies = work_dir / "cookies_search.txt"
            dl_cookies = work_dir / "cookies_dl.txt"
            shutil.copy2(cookies_path, search_cookies)
            shutil.copy2(cookies_path, dl_cookies)

        # Cover-first optimization: if official cover is available, skip downloading YouTube thumbnail
        raw_cover: Path | None = None
        direct_cover_raw = work_dir / "direct_cover_raw"
        spotify_cover_raw = work_dir / "spotify_cover_raw"
        if item.cover_url and _fetch_cover_from_url(item.cover_url, direct_cover_raw):
            raw_cover = direct_cover_raw
        elif _fetch_spotify_cover(item.track_id, spotify_cover_raw):
            raw_cover = spotify_cover_raw

        candidate = _search_youtube(item, search_cookies, blocked_keywords=blocked_keywords)
        video_id = candidate.get("id") or ""
        video_url = candidate.get("url") or (
            f"https://www.youtube.com/watch?v={video_id}" if video_id else ""
        )
        if not video_url:
            raise DownloadError("Matched YouTube entry has no playable URL.")
        if not video_url.startswith("http"):
            video_url = f"https://www.youtube.com/watch?v={video_url}"

        matched_title = str(candidate.get("title") or item.track_name)
        stem = "audio"

        ydl_opts: dict[str, Any] = _apply_pot_provider_opts(
            {
                "format": "bestaudio[ext=m4a]/bestaudio/best" if is_m4a_mode else "bestaudio/best",
                "outtmpl": str(work_dir / f"{stem}.%(ext)s"),
                "noplaylist": True,
                "writethumbnail": raw_cover is None,
                "quiet": True,
                "no_warnings": True,
                "retries": 3,
                "fragment_retries": 3,
                "socket_timeout": 30,
                "sleep_requests": 0.25,
            }
        )
        if not is_m4a_mode:
            ydl_opts["postprocessors"] = [
                {
                    "key": "FFmpegExtractAudio",
                    "preferredcodec": "mp3",
                    "preferredquality": str(bitrate),
                }
            ]
        if dl_cookies and dl_cookies.exists():
            ydl_opts["cookiefile"] = str(dl_cookies)

        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([video_url])

        if raw_cover is None:
            for ext in ("jpg", "jpeg", "png", "webp"):
                found = list(work_dir.glob(f"*.{ext}"))
                if found:
                    raw_cover = found[0]
                    break

        cover_jpg, tg_thumb_jpg = _prepare_cover_images(raw_cover, work_dir)

        if is_m4a_mode:
            audio_path = work_dir / f"{stem}.m4a"
            if not audio_path.exists():
                non_m4a = [
                    p
                    for p in work_dir.glob(f"{stem}.*")
                    if p.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp", ".txt", ".part")
                ]
                if not non_m4a:
                    raise DownloadError("Audio download failed (output file missing).")
                if non_m4a[0].suffix.lower() == ".m4a":
                    audio_path = non_m4a[0]
                else:
                    _transcode_to_m4a(non_m4a[0], audio_path, 192)
                    non_m4a[0].unlink(missing_ok=True)

            duration_sec = _tag_m4a(audio_path, item, cover_jpg)
            size_bytes = audio_path.stat().st_size
            for fallback_br in (128, 96):
                if size_bytes <= TELEGRAM_MAX_BYTES:
                    break
                reenc_path = work_dir / f"audio_{fallback_br}k.m4a"
                _transcode_to_m4a(audio_path, reenc_path, fallback_br)
                duration_sec = _tag_m4a(reenc_path, item, cover_jpg)
                audio_path.unlink(missing_ok=True)
                reenc_path.replace(audio_path)
                size_bytes = audio_path.stat().st_size

            if size_bytes > TELEGRAM_MAX_BYTES:
                raise DownloadError(
                    f"Prepared M4A is {size_bytes / (1024 * 1024):.1f} MB, exceeding Telegram Bot API limit."
                )

            return DownloadedAudio(
                work_dir=work_dir,
                mp3_path=audio_path,
                thumbnail_path=tg_thumb_jpg,
                file_size_bytes=size_bytes,
                duration_seconds=duration_sec,
                source_url=video_url,
                matched_title=matched_title,
                mime_type="audio/mp4",
                file_ext=".m4a",
            )

        mp3_path = work_dir / f"{stem}.mp3"
        if not mp3_path.exists():
            mp3_candidates = list(work_dir.glob("*.mp3"))
            if not mp3_candidates:
                raise DownloadError("MP3 conversion failed (output file missing).")
            mp3_path = mp3_candidates[0]

        duration_sec = _tag_mp3(mp3_path, item, cover_jpg)
        size_bytes = mp3_path.stat().st_size
        for fallback_br in (192, 128, 96):
            if size_bytes <= TELEGRAM_MAX_BYTES:
                break
            if int(bitrate) <= fallback_br and fallback_br != 96:
                continue
            reenc_path = work_dir / f"audio_{fallback_br}k.mp3"
            _reencode_mp3(mp3_path, reenc_path, fallback_br)
            duration_sec = _tag_mp3(reenc_path, item, cover_jpg)
            mp3_path.unlink(missing_ok=True)
            reenc_path.replace(mp3_path)
            size_bytes = mp3_path.stat().st_size

        if size_bytes > TELEGRAM_MAX_BYTES:
            raise DownloadError(
                f"Prepared MP3 is {size_bytes / (1024 * 1024):.1f} MB, exceeding Telegram Bot API limit."
            )

        return DownloadedAudio(
            work_dir=work_dir,
            mp3_path=mp3_path,
            thumbnail_path=tg_thumb_jpg,
            file_size_bytes=size_bytes,
            duration_seconds=duration_sec,
            source_url=video_url,
            matched_title=matched_title,
            mime_type="audio/mpeg",
            file_ext=".mp3",
        )
    except Exception:
        shutil.rmtree(work_dir, ignore_errors=True)
        raise
