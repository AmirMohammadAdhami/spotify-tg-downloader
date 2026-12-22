"""Comprehensive unit and integration tests for Spotify-to-Telegram Downloader."""

from __future__ import annotations

import csv
import io
import json
import threading
import time
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.artist_fetcher import ArtistDiscoveryResult, fetch_artists_tracks
from app.backup_matcher import parse_backup_csv_file
from app.config import ConfigManager
from app.csv_parser import TrackItem, filter_tracks, parse_csv_file, parse_csv_text
from app.db import StateDB
from app.downloader import (
    DownloadedAudio,
    DownloadError,
    _pick_best_candidate,
    _prepare_cover_images,
    _score_candidate,
)
from app.main import create_app
from app.telegram_sender import (
    TelegramConfigError,
    TelegramSendError,
    send_audio_to_telegram,
)
from app.worker import JobWorker

REPO_ROOT = Path(__file__).resolve().parent.parent
REAL_CSV = REPO_ROOT / "Liked_Songs.csv"
REAL_BACKUP_CSV = REPO_ROOT / "backup-2026-12-13_14-31-44-tracks.csv"


def _sample_item(row: int = 1, uri: str = "spotify:track:abc", name: str = "Taskhir", artist: str = "Fadaei", dur_ms: int = 240000) -> TrackItem:
    return TrackItem(
        row_number=row,
        track_uri=uri,
        track_id=uri.split(":")[-1],
        track_name=name,
        artist_names=artist,
        album_name="Test Album",
        release_date="2023-01-01",
        duration_ms=dur_ms,
        isrc="US123456",
        raw_row={"Track URI": uri, "Track Name": name, "Artist Name(s)": artist},
    )


@pytest.mark.skipif(not REAL_CSV.exists(), reason="Liked_Songs.csv not present in workspace")
def test_parse_real_liked_songs_csv():
    assert REAL_CSV.exists(), "Liked_Songs.csv missing in workspace"
    tracks = parse_csv_file(REAL_CSV)
    assert len(tracks) > 0
    assert tracks[0].row_number == 1
    assert tracks[-1].row_number == len(tracks)
    assert all(t.track_name and t.artist_names for t in tracks)

    # Split and limit
    half = len(tracks) // 2
    first_half = filter_tracks(tracks, start_row=1, end_row=half)
    second_half = filter_tracks(tracks, start_row=half + 1, end_row=len(tracks))
    assert len(first_half.to_process) == half
    assert len(second_half.to_process) == len(tracks) - half

    # Skip already sent and apply limit after skipping
    skip_n = min(10, len(tracks) // 3)
    sent = {t.track_uri for t in tracks[:skip_n]}
    limited = filter_tracks(tracks, start_row=1, end_row=len(tracks), limit=20, skip_uris=sent)
    assert limited.matched_range_search == len(tracks)
    assert limited.skipped_already_sent == skip_n
    assert len(limited.to_process) <= 20
    assert limited.to_process[0].row_number == skip_n + 1


def test_filter_search_and_multi_artist():
    csv_text = (
        "Track URI,Track Name,Artist Name(s),Album Name,Release Date,Duration (ms),ISRC\n"
        'spotify:track:1,"Menare","Fadaei;Shapur","Rend",2026-01-05,264600,US1\n'
        'spotify:track:2,"Blue Jeans","Lana Del Rey","Born To Die",2012-01-01,209440,GB1\n'
    )
    items = parse_csv_text(csv_text)
    assert items[0].artists_display == "Fadaei, Shapur"
    assert items[0].primary_artist == "Fadaei"

    res = filter_tracks(items, search="shapur")
    assert len(res.to_process) == 1
    assert res.to_process[0].track_name == "Menare"


def test_candidate_scoring_avoids_remixes_and_long_mixes():
    item = _sample_item(name="Blue Jeans", artist="Lana Del Rey", dur_ms=209000)
    entries = [
        {"id": "mix", "title": "Lana Del Rey 1 Hour Chill Mix", "duration": 3600, "channel": "Random"},
        {"id": "slowed", "title": "Blue Jeans (slowed + reverb)", "duration": 210, "channel": "Edits"},
        {"id": "remix_same_dur", "title": "Lana Del Rey - Blue Jeans (Remix)", "duration": 209, "channel": "Lana Del Rey - Topic"},
        {"id": "mixed_same_dur", "title": "Blue Jeans Mixed by DJ X", "duration": 209, "channel": "DJ"},
        {"id": "official", "title": "Lana Del Rey - Blue Jeans (Official Audio)", "duration": 209, "channel": "Lana Del Rey - Topic"},
    ]
    best = _pick_best_candidate(entries, item)
    assert best is not None
    assert best["id"] == "official"
    assert _score_candidate(entries[0], item) is None
    assert _score_candidate(entries[2], item) is None
    assert _score_candidate(entries[3], item) is None

    # Allowed when the track name itself is a remix
    remix_item = _sample_item(name="Blue Jeans (Remix)", artist="Lana Del Rey", dur_ms=209000)
    assert _score_candidate(entries[2], remix_item) is not None


def test_prepare_cover_images(tmp_path: Path):
    raw = tmp_path / "thumb.png"
    img = Image.new("RGB", (1280, 720), color=(40, 120, 200))
    img.save(raw, format="PNG")

    cover, thumb = _prepare_cover_images(raw, tmp_path)
    assert cover is not None and cover.exists()
    assert thumb is not None and thumb.exists()
    with Image.open(thumb) as im:
        assert im.size[0] == im.size[1]
        assert im.size[0] <= 320
    assert thumb.stat().st_size <= 200 * 1024


def test_state_db_and_failed_csv_export(tmp_path: Path):
    db = StateDB(tmp_path / "state.db")
    t1 = _sample_item(1, "spotify:track:1", "Song 1", "Artist 1")
    t2 = _sample_item(2, "spotify:track:2", "Song 2", "Artist 2")
    t3 = _sample_item(3, "spotify:track:3", "Song 3", "Artist 3")

    db.mark_sent(t1, target_channel="main", file_size_bytes=5_000_000)
    db.mark_sent(t2, target_channel="large", file_size_bytes=25_000_000)
    db.mark_failed(t3, error_message="No matching audio found")

    assert db.get_sent_uris() == {"spotify:track:1", "spotify:track:2"}
    counts = db.get_summary_counts()
    assert counts == {"sent_total": 2, "sent_main": 1, "sent_large": 1, "failed_total": 1}

    failed_csv = db.export_failed_csv().decode("utf-8-sig")
    rows = list(csv.DictReader(io.StringIO(failed_csv)))
    assert len(rows) == 1
    assert rows[0]["Track URI"] == "spotify:track:3"
    assert rows[0]["Error Reason"] == "No matching audio found"
    db.close()


def _make_dummy_audio(tmp_path: Path, size_bytes: int) -> DownloadedAudio:
    work_dir = tmp_path / f"work_{size_bytes}"
    work_dir.mkdir(parents=True, exist_ok=True)
    mp3 = work_dir / "audio.mp3"
    mp3.write_bytes(b"ID3" + b"\x00" * max(0, size_bytes - 3))
    thumb = work_dir / "thumb.jpg"
    Image.new("RGB", (100, 100), color=(10, 20, 30)).save(thumb, format="JPEG")
    return DownloadedAudio(
        work_dir=work_dir,
        mp3_path=mp3,
        thumbnail_path=thumb,
        file_size_bytes=size_bytes,
        duration_seconds=200,
        source_url="https://youtube.com/watch?v=test",
        matched_title="Test",
    )


def test_telegram_channel_routing_and_429_retry(tmp_path: Path):
    calls: list[dict] = []

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url, data=None, files=None):
            calls.append({"url": url, "data": dict(data or {}), "file_keys": list((files or {}).keys())})
            if len(calls) == 1:
                return httpx.Response(
                    429,
                    json={"ok": False, "error_code": 429, "description": "Too Many Requests", "parameters": {"retry_after": 0}},
                )
            return httpx.Response(200, json={"ok": True, "result": {"message_id": 99}})

    item = _sample_item()
    small_audio = _make_dummy_audio(tmp_path, 5 * 1024 * 1024)
    large_audio = _make_dummy_audio(tmp_path, 25 * 1024 * 1024)

    with patch("app.telegram_sender.httpx.Client", FakeClient):
        res_small = send_audio_to_telegram(
            bot_token="123:ABC",
            main_channel_id="@main_ch",
            large_channel_id="@large_ch",
            size_threshold_mb=20.0,
            item=item,
            audio=small_audio,
        )
        assert res_small.target_channel == "main"
        assert res_small.chat_id == "@main_ch"
        assert len(calls) == 2
        assert "caption" not in calls[-1]["data"]
        assert "thumbnail" in calls[-1]["file_keys"]

        res_large = send_audio_to_telegram(
            bot_token="123:ABC",
            main_channel_id="@main_ch",
            large_channel_id="@large_ch",
            size_threshold_mb=20.0,
            item=item,
            audio=large_audio,
        )
        assert res_large.target_channel == "large"
        assert res_large.chat_id == "@large_ch"

        # Missing large channel raises TelegramSendError
        with pytest.raises(TelegramSendError):
            send_audio_to_telegram(
                bot_token="123:ABC",
                main_channel_id="@main_ch",
                large_channel_id="",
                size_threshold_mb=20.0,
                item=item,
                audio=large_audio,
            )


def test_telegram_401_raises_config_error(tmp_path: Path):
    class Fake401Client:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url, data=None, files=None):
            return httpx.Response(401, json={"ok": False, "error_code": 401, "description": "Unauthorized"})

    audio = _make_dummy_audio(tmp_path, 1024)
    with patch("app.telegram_sender.httpx.Client", Fake401Client):
        with pytest.raises(TelegramConfigError):
            send_audio_to_telegram(
                bot_token="bad:token",
                main_channel_id="@main_ch",
                large_channel_id="@large_ch",
                size_threshold_mb=20.0,
                item=_sample_item(),
                audio=audio,
            )


def test_api_auth_config_upload_and_worker_flow(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("ADMIN_PASSWORD", "secret-pass")
    cfg = ConfigManager(data_dir=tmp_path / "data", temp_dir=tmp_path / "tmp")
    db = StateDB(cfg.db_path)

    fail_first_track2 = True

    def mock_downloader(item: TrackItem, *, temp_root: Path, bitrate: str, cookies_path):
        if item.row_number == 2 and fail_first_track2:
            raise DownloadError("Mock YouTube 404")
        size = 25 * 1024 * 1024 if item.row_number == 3 else 4 * 1024 * 1024
        work_dir = temp_root / f"dl_{item.row_number}"
        work_dir.mkdir(parents=True, exist_ok=True)
        mp3 = work_dir / "track.mp3"
        mp3.write_bytes(b"MP3" + b"\x00" * 100)
        return DownloadedAudio(
            work_dir=work_dir,
            mp3_path=mp3,
            thumbnail_path=None,
            file_size_bytes=size,
            duration_seconds=180,
            source_url="https://youtube.com/watch?v=mock",
            matched_title=item.track_name,
        )

    sent_records: list[tuple[int, str]] = []

    def mock_sender(*, bot_token, main_channel_id, large_channel_id, size_threshold_mb, item, audio, stop_event):
        target = "large" if audio.file_size_bytes > int(size_threshold_mb * 1024 * 1024) else "main"
        sent_records.append((item.row_number, target))
        from app.telegram_sender import SendResult
        return SendResult(
            target_channel=target,
            chat_id=large_channel_id if target == "large" else main_channel_id,
            message_id=100 + item.row_number,
            file_size_bytes=audio.file_size_bytes,
        )

    worker = JobWorker(cfg, db, downloader_fn=mock_downloader, sender_fn=mock_sender)
    app = create_app(config_manager=cfg, db=db, worker=worker)
    client = TestClient(app)

    # Unauthenticated blocked
    assert client.get("/api/config").status_code == 401
    assert client.get("/api/health").status_code == 200

    # Login wrong password
    assert client.post("/api/login", json={"password": "wrong"}).status_code == 401
    # Login correct password
    assert client.post("/api/login", json={"password": "secret-pass"}).status_code == 200

    # Save config with token, then update without wiping token
    r = client.post(
        "/api/config",
        json={
            "telegram_bot_token": "123456:ABCDEF",
            "main_channel_id": "@main_ch",
            "large_channel_id": "@large_ch",
            "audio_bitrate": "320",
            "delay_seconds": 0.5,
        },
    )
    assert r.status_code == 200
    assert r.json()["has_bot_token"] is True

    r2 = client.post("/api/config", json={"main_channel_id": "@main_ch_updated"})
    assert r2.status_code == 200
    assert r2.json()["has_bot_token"] is True
    assert cfg.get_settings().telegram_bot_token == "123456:ABCDEF"

    # Upload invalid cookies rejected, valid Netscape cookies accepted
    bad_c = client.post("/api/upload-cookies", files={"file": ("cookies.txt", b"not netscape", "text/plain")})
    assert bad_c.status_code == 400
    good_c = client.post(
        "/api/upload-cookies",
        files={"file": ("cookies.txt", b"# Netscape HTTP Cookie File\n.youtube.com\tTRUE\t/\tTRUE\t0\tSID\tabc\n", "text/plain")},
    )
    assert good_c.status_code == 200

    # Upload 3-track CSV
    csv_bytes = (
        "Track URI,Track Name,Artist Name(s),Album Name,Release Date,Duration (ms),ISRC\n"
        "spotify:track:1,Song One,Artist A,Alb,2024-01-01,180000,ISRC1\n"
        "spotify:track:2,Song Two,Artist B,Alb,2024-01-01,180000,ISRC2\n"
        "spotify:track:3,Song Three,Artist C,Alb,2024-01-01,180000,ISRC3\n"
    ).encode("utf-8")
    up = client.post("/api/upload-csv", files={"file": ("my_songs.csv", csv_bytes, "text/csv")})
    assert up.status_code == 200
    assert up.json()["total_tracks"] == 3

    # Start job
    start_resp = client.post("/api/job/start", json={"start_row": 1, "end_row": 3, "skip_sent": True})
    assert start_resp.status_code == 200
    worker.wait_until_idle(timeout=10.0)

    st = client.get("/api/status").json()
    assert st["job"]["state"] == "idle"
    assert st["db_summary"] == {"sent_total": 2, "sent_main": 1, "sent_large": 1, "failed_total": 1}
    assert sorted(sent_records) == [(1, "main"), (3, "large")]
    # Temp directory cleaned up immediately!
    assert list(cfg.temp_dir.iterdir()) == []

    # Preview now skips the 2 already-sent tracks
    prev = client.get("/api/csv/preview?start_row=1&end_row=3&skip_sent=true").json()
    assert prev["skipped_already_sent"] == 2
    assert prev["ready_to_send"] == 1

    # Download failed CSV
    dl = client.get("/api/failed/download")
    assert dl.status_code == 200
    assert "Song Two" in dl.text

    # Retry failed now succeeds
    fail_first_track2 = False
    retry_resp = client.post("/api/job/retry-failed", json={})
    assert retry_resp.status_code == 200
    worker.wait_until_idle(timeout=10.0)

    st2 = client.get("/api/status").json()
    assert st2["db_summary"] == {"sent_total": 3, "sent_main": 2, "sent_large": 1, "failed_total": 0}

    # Web UI HTML is served cleanly
    ui_resp = client.get("/")
    assert ui_resp.status_code == 200
    assert "Spotify" in ui_resp.text
    db.close()


def test_worker_pause_resume_and_stop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("ADMIN_PASSWORD", "secret")
    cfg = ConfigManager(data_dir=tmp_path / "data", temp_dir=tmp_path / "tmp")
    cfg.update_settings(
        telegram_bot_token="123:ABC",
        main_channel_id="@main",
        delay_seconds=0.5,
    )
    csv_bytes = (
        "Track URI,Track Name,Artist Name(s),Album Name,Release Date,Duration (ms),ISRC\n"
        + "\n".join(
            f"spotify:track:{i},Track {i},Artist {i},Alb,2024-01-01,180000,IS{i}"
            for i in range(1, 6)
        )
    ).encode("utf-8")
    cfg.csv_path.write_bytes(csv_bytes)

    db = StateDB(cfg.db_path)
    first_started = threading.Event()

    def slow_downloader(item: TrackItem, *, temp_root: Path, bitrate: str, cookies_path):
        first_started.set()
        time.sleep(0.15)
        work_dir = temp_root / f"dl_{item.row_number}"
        work_dir.mkdir(parents=True, exist_ok=True)
        mp3 = work_dir / "t.mp3"
        mp3.write_bytes(b"MP3" * 20)
        return DownloadedAudio(
            work_dir=work_dir,
            mp3_path=mp3,
            thumbnail_path=None,
            file_size_bytes=60,
            duration_seconds=180,
            source_url="https://youtube.com/watch?v=1",
            matched_title=item.track_name,
        )

    def fast_sender(*, bot_token, main_channel_id, large_channel_id, size_threshold_mb, item, audio, stop_event):
        from app.telegram_sender import SendResult
        return SendResult(target_channel="main", chat_id=main_channel_id, message_id=item.row_number, file_size_bytes=60)

    worker = JobWorker(cfg, db, downloader_fn=slow_downloader, sender_fn=fast_sender)
    app = create_app(config_manager=cfg, db=db, worker=worker)
    client = TestClient(app)
    assert client.post("/api/login", json={"password": "secret"}).status_code == 200

    assert client.post("/api/job/start", json={"start_row": 1, "end_row": 5}).status_code == 200
    assert first_started.wait(timeout=3.0)

    p = client.post("/api/job/pause")
    assert p.status_code == 200
    assert p.json()["state"] == "paused"

    r = client.post("/api/job/resume")
    assert r.status_code == 200
    assert r.json()["state"] == "running"

    s = client.post("/api/job/stop")
    assert s.status_code == 200
    worker.wait_until_idle(timeout=5.0)
    assert worker.get_status()["state"] == "idle"
    db.close()


def test_parallel_download_workers_order_uniqueness_and_rate_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("ADMIN_PASSWORD", "secret")
    cfg = ConfigManager(data_dir=tmp_path / "data", temp_dir=tmp_path / "tmp")
    cfg.update_settings(
        telegram_bot_token="123:ABC",
        main_channel_id="@main",
        download_workers=3,
        delay_seconds=0.5,
    )
    csv_bytes = (
        "Track URI,Track Name,Artist Name(s),Album Name,Release Date,Duration (ms),ISRC\n"
        + "\n".join(
            f"spotify:track:{i},Track {i},Artist {i},Alb,2024-01-01,180000,IS{i}"
            for i in range(1, 7)
        )
    ).encode("utf-8")
    cfg.csv_path.write_bytes(csv_bytes)

    db = StateDB(cfg.db_path)
    dl_lock = threading.Lock()
    active_downloads = 0
    max_concurrent_downloads = 0
    downloaded_rows: list[int] = []
    sent_rows: list[int] = []
    send_timestamps: list[float] = []

    def parallel_downloader(item: TrackItem, *, temp_root: Path, bitrate: str, cookies_path):
        nonlocal active_downloads, max_concurrent_downloads
        with dl_lock:
            active_downloads += 1
            max_concurrent_downloads = max(max_concurrent_downloads, active_downloads)
            downloaded_rows.append(item.row_number)
        try:
            time.sleep(0.25)
            work_dir = temp_root / f"pdl_{item.row_number}"
            work_dir.mkdir(parents=True, exist_ok=True)
            mp3 = work_dir / "t.mp3"
            mp3.write_bytes(b"MP3" * 20)
            return DownloadedAudio(
                work_dir=work_dir,
                mp3_path=mp3,
                thumbnail_path=None,
                file_size_bytes=60,
                duration_seconds=180,
                source_url="https://youtube.com/watch?v=1",
                matched_title=item.track_name,
            )
        finally:
            with dl_lock:
                active_downloads -= 1

    def ordered_sender(*, bot_token, main_channel_id, large_channel_id, size_threshold_mb, item, audio, stop_event):
        sent_rows.append(item.row_number)
        send_timestamps.append(time.monotonic())
        from app.telegram_sender import SendResult
        return SendResult(target_channel="main", chat_id=main_channel_id, message_id=item.row_number, file_size_bytes=60)

    worker = JobWorker(cfg, db, downloader_fn=parallel_downloader, sender_fn=ordered_sender)
    app = create_app(config_manager=cfg, db=db, worker=worker)
    client = TestClient(app)
    assert client.post("/api/login", json={"password": "secret"}).status_code == 200

    # Verify download_workers setting persists through API
    cfg_resp = client.post("/api/config", json={"download_workers": 3, "delay_seconds": 0.5})
    assert cfg_resp.status_code == 200
    assert cfg_resp.json()["download_workers"] == 3

    assert client.post("/api/job/start", json={"start_row": 1, "end_row": 6}).status_code == 200
    worker.wait_until_idle(timeout=15.0)

    # Every row downloaded exactly once, no misses, parallel concurrency > 1
    assert sorted(downloaded_rows) == [1, 2, 3, 4, 5, 6]
    assert len(downloaded_rows) == 6
    assert max_concurrent_downloads >= 2

    # All 6 tracks sent (uniquely, no misses) and spaced by >= ~0.5s
    assert sorted(sent_rows) == [1, 2, 3, 4, 5, 6]
    assert len(sent_rows) == 6
    for i in range(1, len(send_timestamps)):
        assert send_timestamps[i] - send_timestamps[i - 1] >= 0.45

    # All temporary files cleaned up
    assert list(cfg.temp_dir.iterdir()) == []
    db.close()


def test_bot_block_auto_pauses_after_three_consecutive_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("ADMIN_PASSWORD", "secret")
    cfg = ConfigManager(data_dir=tmp_path / "data", temp_dir=tmp_path / "tmp")
    cfg.update_settings(
        telegram_bot_token="123:ABC",
        main_channel_id="@main",
        download_workers=1,
        delay_seconds=0.5,
    )
    csv_bytes = (
        "Track URI,Track Name,Artist Name(s),Album Name,Release Date,Duration (ms),ISRC\n"
        + "\n".join(
            f"spotify:track:{i},Track {i},Artist {i},Alb,2024-01-01,180000,IS{i}"
            for i in range(1, 6)
        )
    ).encode("utf-8")
    cfg.csv_path.write_bytes(csv_bytes)
    db = StateDB(cfg.db_path)

    def bot_blocked_downloader(item: TrackItem, *, temp_root: Path, bitrate: str, cookies_path):
        raise DownloadError("ERROR: [youtube] xyz: Sign in to confirm you’re not a bot.")

    worker = JobWorker(cfg, db, downloader_fn=bot_blocked_downloader)
    app = create_app(config_manager=cfg, db=db, worker=worker)
    client = TestClient(app)
    assert client.post("/api/login", json={"password": "secret"}).status_code == 200
    assert client.post("/api/job/start", json={"start_row": 1, "end_row": 5}).status_code == 200

    # Wait briefly until worker auto-pauses after 3 consecutive bot-block errors
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        st = worker.get_status()
        if st["state"] == "paused":
            break
        time.sleep(0.05)

    assert worker.get_status()["state"] == "paused"
    assert worker.get_status()["failed_count"] == 3

    client.post("/api/job/stop")
    worker.wait_until_idle(timeout=5.0)
    db.close()


def test_downloader_isolates_master_cookies_file(tmp_path: Path):
    master_cookies = tmp_path / "cookies.txt"
    original_content = "# Netscape HTTP Cookie File\n.youtube.com\tTRUE\t/\tTRUE\t0\tSID\tabc\n"
    master_cookies.write_text(original_content, encoding="utf-8")

    observed_cookiefiles: list[Path] = []

    class FakeYDL:
        def __init__(self, opts):
            cf = opts.get("cookiefile")
            if cf:
                p = Path(cf)
                observed_cookiefiles.append(p)
                # Simulate yt-dlp truncating/mutating cookiefile on exit
                p.write_text("# mutated", encoding="utf-8")

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def extract_info(self, q, download=False):
            return {"entries": [{"id": "vid1", "title": "Song", "duration": 240, "channel": "Artist - Topic"}]}

        def download(self, urls):
            raise DownloadError("stop after checking cookiefile")

    with patch("app.downloader.yt_dlp.YoutubeDL", FakeYDL):
        from app.downloader import download_and_prepare_track

        with pytest.raises(DownloadError):
            download_and_prepare_track(
                _sample_item(),
                temp_root=tmp_path / "tmp",
                cookies_path=master_cookies,
            )

    assert len(observed_cookiefiles) == 2
    assert all(p != master_cookies for p in observed_cookiefiles)
    assert master_cookies.read_text(encoding="utf-8") == original_content


def test_pot_provider_env_wired_into_ydl_opts_and_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("POT_PROVIDER_URL", "http://bgutil-provider:4416")
    monkeypatch.setenv("ADMIN_PASSWORD", "secret")

    from app.downloader import _apply_pot_provider_opts

    opts = _apply_pot_provider_opts({"quiet": True})
    assert opts["extractor_args"]["youtubepot-bgutilhttp"]["base_url"] == [
        "http://bgutil-provider:4416"
    ]

    cfg = ConfigManager(data_dir=tmp_path / "data", temp_dir=tmp_path / "tmp")
    db = StateDB(cfg.db_path)
    worker = JobWorker(cfg, db)
    app = create_app(config_manager=cfg, db=db, worker=worker)
    client = TestClient(app)
    assert client.post("/api/login", json={"password": "secret"}).status_code == 200

    with patch("app.main.httpx.get", return_value=httpx.Response(200, json={"version": "2.0.2"})):
        r = client.get("/api/config")
        assert r.status_code == 200
        assert r.json()["pot_provider_configured"] is True
        assert r.json()["pot_provider_ok"] is True
    db.close()


@pytest.mark.skipif(not REAL_BACKUP_CSV.exists(), reason="Real backup CSV not present in workspace")
def test_parse_real_backup_csv_and_matching():
    assert REAL_BACKUP_CSV.exists(), "Real backup CSV missing"
    idx = parse_backup_csv_file(REAL_BACKUP_CSV)
    assert idx.total_tracks == 3354
    assert idx.unique_artist_count == 1361

    # Exact and feat-stripped matching
    assert idx.contains("Marize Ham", "Hiphopologist;Ashkan Kagan;Sogand") is True
    assert idx.contains("TKN", "ROSALÍA") is True
    assert idx.contains("TKN (feat. Travis Scott)", "ROSALÍA, Travis Scott") is True

    # Same title by DIFFERENT artist must NOT match
    assert idx.contains("Ghost", "NonExistent Artist 999") is False
    assert idx.contains("Ghost", "Justin Bieber") is True
    assert idx.contains("Ghost", "Lenna;SamanBeats") is True

    # Different Persian artist names sharing prefix must NOT match
    assert idx.contains("PLAYBOYCARTI", "Ali") is False


def test_backup_csv_upload_preview_and_filtered_job(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("ADMIN_PASSWORD", "secret")
    cfg = ConfigManager(data_dir=tmp_path / "data", temp_dir=tmp_path / "tmp")
    cfg.update_settings(telegram_bot_token="123:ABC", main_channel_id="@main", delay_seconds=0.5)
    db = StateDB(cfg.db_path)

    sent_titles: list[str] = []

    def mock_dl(item: TrackItem, *, temp_root: Path, bitrate: str, cookies_path):
        wd = temp_root / f"b_{item.row_number}"
        wd.mkdir(parents=True, exist_ok=True)
        mp3 = wd / "a.mp3"
        mp3.write_bytes(b"MP3" * 20)
        return DownloadedAudio(
            work_dir=wd,
            mp3_path=mp3,
            thumbnail_path=None,
            file_size_bytes=60,
            duration_seconds=180,
            source_url="https://youtube.com/watch?v=1",
            matched_title=item.track_name,
        )

    def mock_send(*, bot_token, main_channel_id, large_channel_id, size_threshold_mb, item, audio, stop_event):
        sent_titles.append(item.track_name)
        from app.telegram_sender import SendResult
        return SendResult(target_channel="main", chat_id=main_channel_id, message_id=item.row_number, file_size_bytes=60)

    worker = JobWorker(cfg, db, downloader_fn=mock_dl, sender_fn=mock_send)
    app = create_app(config_manager=cfg, db=db, worker=worker)
    client = TestClient(app)
    assert client.post("/api/login", json={"password": "secret"}).status_code == 200

    # Upload backup CSV with 2 songs
    backup_bytes = (
        "Track Name,Artist Name(s)\n"
        '"Taskhir","Fadaei"\n'
        '"Not Afraid","Eminem"\n'
    ).encode("utf-8")
    b_up = client.post("/api/upload-backup-csv", files={"file": ("backup.csv", backup_bytes, "text/csv")})
    assert b_up.status_code == 200
    assert b_up.json()["total_tracks"] == 2

    # Upload Liked_Songs CSV with 3 songs (2 already in backup, 1 brand new)
    liked_bytes = (
        "Track URI,Track Name,Artist Name(s),Album Name,Release Date,Duration (ms),ISRC\n"
        'spotify:track:1,"Taskhir","Fadaei","Taskhir",2022-12-16,242742,IS1\n'
        'spotify:track:2,"Not Afraid","Eminem","Recovery",2010-01-01,240000,IS2\n'
        'spotify:track:3,"Azadi","Fadaei","Rend",2026-01-05,180338,IS3\n'
    ).encode("utf-8")
    assert client.post("/api/upload-csv", files={"file": ("Liked_Songs.csv", liked_bytes, "text/csv")}).status_code == 200

    prev = client.get("/api/csv/preview?exclude_backup=true&skip_sent=true").json()
    assert prev["skipped_in_backup"] == 2
    assert prev["ready_to_send"] == 1

    assert client.post("/api/job/start", json={"exclude_backup": True, "skip_sent": True}).status_code == 200
    worker.wait_until_idle(timeout=10.0)
    assert sent_titles == ["Azadi"]
    db.close()


def test_backup_artists_list_discover_and_start_15_days(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("ADMIN_PASSWORD", "secret")
    cfg = ConfigManager(data_dir=tmp_path / "data", temp_dir=tmp_path / "tmp")
    cfg.update_settings(telegram_bot_token="123:ABC", main_channel_id="@main", delay_seconds=0.5)
    db = StateDB(cfg.db_path)

    sent_tracks: list[str] = []

    def mock_dl(item: TrackItem, *, temp_root: Path, bitrate: str, cookies_path):
        wd = temp_root / f"art_{item.row_number}"
        wd.mkdir(parents=True, exist_ok=True)
        mp3 = wd / "a.mp3"
        mp3.write_bytes(b"MP3" * 20)
        return DownloadedAudio(
            work_dir=wd,
            mp3_path=mp3,
            thumbnail_path=None,
            file_size_bytes=60,
            duration_seconds=180,
            source_url="https://youtube.com/watch?v=1",
            matched_title=item.track_name,
        )

    def mock_send(*, bot_token, main_channel_id, large_channel_id, size_threshold_mb, item, audio, stop_event):
        sent_tracks.append(item.track_name)
        from app.telegram_sender import SendResult
        return SendResult(target_channel="main", chat_id=main_channel_id, message_id=item.row_number, file_size_bytes=60)

    def mock_artist_fetcher(artists: list[str], *, recent_days: int | None = None):
        return ArtistDiscoveryResult(
            tracks=[
                _sample_item(1, "deezer:track:100", "Marize Ham", "Hiphopologist;Ashkan Kagan"),
                _sample_item(2, "deezer:track:200", "Brand New 15d Song", "Hiphopologist"),
            ],
            artist_errors=[],
        )

    worker = JobWorker(cfg, db, downloader_fn=mock_dl, sender_fn=mock_send)
    app = create_app(
        config_manager=cfg,
        db=db,
        worker=worker,
        artist_fetcher_fn=mock_artist_fetcher,
    )
    client = TestClient(app)
    assert client.post("/api/login", json={"password": "secret"}).status_code == 200

    # Upload backup CSV (use real file if present, otherwise inline sample)
    backup_bytes = (
        REAL_BACKUP_CSV.read_bytes()
        if REAL_BACKUP_CSV.exists()
        else (
            "Track Name,Artist Name(s)\n"
            '"Marize Ham","Hiphopologist;Ashkan Kagan;Sogand"\n'
            '"Jiringi","Hiphopologist"\n'
        ).encode("utf-8")
    )
    assert client.post(
        "/api/upload-backup-csv",
        files={"file": ("backup.csv", backup_bytes, "text/csv")},
    ).status_code == 200

    # Search artist list from backup
    res_artists = client.get("/api/backup/artists?q=Hiphop").json()
    assert res_artists["backup_csv_exists"] is True
    assert any(a["name"] == "Hiphopologist" and a["track_count"] >= 2 for a in res_artists["artists"])

    # Discover recent 15 days -> existing backup track excluded, new track ready
    disc = client.post(
        "/api/artists/discover",
        json={"artists": ["Hiphopologist"], "recent_days": 15, "exclude_backup": True, "skip_sent": True},
    )
    assert disc.status_code == 200
    djson = disc.json()
    assert djson["total_found"] == 2
    assert djson["skipped_in_backup"] == 1
    assert djson["ready_count"] == 1
    assert djson["tracks"][0]["status"] == "in_backup"
    assert djson["tracks"][1]["status"] == "ready"

    # Start downloading only the new track
    st = client.post(
        "/api/artists/start",
        json={"artists": ["Hiphopologist"], "recent_days": 15, "exclude_backup": True, "skip_sent": True},
    )
    assert st.status_code == 200
    worker.wait_until_idle(timeout=10.0)
    assert sent_tracks == ["Brand New 15d Song"]
    db.close()


def test_artist_fetcher_deezer_recent_and_dedup():
    from datetime import datetime, timedelta, timezone

    today = datetime.now(timezone.utc).date()
    recent_date = (today - timedelta(days=3)).isoformat()
    old_date = (today - timedelta(days=60)).isoformat()

    class FakeDeezerClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def get(self, url, params=None):
            req = httpx.Request("GET", url)
            if "/search/artist" in url:
                return httpx.Response(200, request=req, json={"data": [{"id": 77, "name": "Fadaei", "nb_fan": 50000}]})
            if "/artist/77/albums" in url:
                return httpx.Response(
                    200,
                    request=req,
                    json={
                        "data": [
                            {"id": 10, "title": "New Single", "release_date": recent_date, "record_type": "single", "cover_xl": "https://img/10.jpg"},
                            {"id": 11, "title": "New Album", "release_date": recent_date, "record_type": "album", "cover_xl": "https://img/11.jpg"},
                            {"id": 12, "title": "Old Album", "release_date": old_date, "record_type": "album", "cover_xl": "https://img/12.jpg"},
                        ]
                    },
                )
            if "/album/10/tracks" in url:
                return httpx.Response(
                    200,
                    request=req,
                    json={"data": [{"id": 1001, "title": "Taskhir", "duration": 240, "artist": {"name": "Fadaei"}}]},
                )
            if "/album/11/tracks" in url:
                return httpx.Response(
                    200,
                    request=req,
                    json={
                        "data": [
                            {"id": 1002, "title": "Taskhir (Explicit)", "duration": 240, "artist": {"name": "Fadaei"}},
                            {"id": 1003, "title": "Azadi", "duration": 180, "artist": {"name": "Fadaei"}},
                        ]
                    },
                )
            return httpx.Response(404, request=req, json={})

    with patch("app.artist_fetcher.httpx.Client", FakeDeezerClient):
        res = fetch_artists_tracks(["Fadaei"], recent_days=15)

    assert not res.artist_errors
    names = {t.track_name for t in res.tracks}
    # Old album excluded; "Taskhir" & "Taskhir (Explicit)" deduplicated into 1 track
    assert len(res.tracks) == 2
    assert "Azadi" in names
    assert any("Taskhir" in n for n in names)


def test_csv_parsers_handle_cr_and_crlf_newlines():
    from app.backup_matcher import parse_backup_csv_bytes
    from app.csv_parser import parse_csv_bytes

    cr_liked = b'Track URI,Track Name,Artist Name(s)\rspotify:track:1,"Song CR","Artist CR"\r'
    items = parse_csv_bytes(cr_liked)
    assert len(items) == 1
    assert items[0].track_name == "Song CR"

    cr_backup = b'Track Name,Artist Name(s)\r"Song CR","Artist CR"\r'
    idx = parse_backup_csv_bytes(cr_backup)
    assert idx.total_tracks == 1
    assert idx.contains("Song CR", "Artist CR") is True


def test_pause_update_cookies_and_config_applies_on_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("ADMIN_PASSWORD", "secret")
    cfg = ConfigManager(data_dir=tmp_path / "data", temp_dir=tmp_path / "tmp")
    cfg.update_settings(
        telegram_bot_token="123:ABC",
        main_channel_id="@main",
        audio_bitrate="128",
        download_workers=2,
        delay_seconds=0.5,
    )
    cfg.cookies_path.write_text("# Netscape HTTP Cookie File\n.youtube.com\tTRUE\t/\tTRUE\t0\tSID\tOLD_COOKIE\n", encoding="utf-8")

    csv_bytes = (
        "Track URI,Track Name,Artist Name(s),Album Name,Release Date,Duration (ms),ISRC\n"
        + "\n".join(
            f"spotify:track:{i},Track {i},Artist {i},Alb,2024-01-01,180000,IS{i}"
            for i in range(1, 5)
        )
    ).encode("utf-8")
    cfg.csv_path.write_bytes(csv_bytes)
    db = StateDB(cfg.db_path)

    track1_started = threading.Event()
    allow_track1_finish = threading.Event()
    observed_per_track: list[tuple[int, str, str]] = []

    def mock_dl(item: TrackItem, *, temp_root: Path, bitrate: str, cookies_path):
        cookie_txt = cookies_path.read_text(encoding="utf-8") if cookies_path else ""
        if item.row_number == 1:
            track1_started.set()
            allow_track1_finish.wait(timeout=5.0)
        elif item.row_number == 2 and "OLD_COOKIE" in cookie_txt:
            # Wait for pause to be requested while Track 2 is already running with OLD_COOKIE
            time.sleep(0.25)
        if "OLD_COOKIE" in cookie_txt and item.row_number >= 2:
            raise DownloadError("Sign in to confirm you're not a bot (old cookie)")

        wd = temp_root / f"res_{item.row_number}_{bitrate}"
        wd.mkdir(parents=True, exist_ok=True)
        mp3 = wd / "a.mp3"
        mp3.write_bytes(b"MP3" * 20)
        return DownloadedAudio(
            work_dir=wd,
            mp3_path=mp3,
            thumbnail_path=None,
            file_size_bytes=60,
            duration_seconds=180,
            source_url="https://youtube.com/watch?v=1",
            matched_title=item.track_name,
        )

    def mock_send(*, bot_token, main_channel_id, large_channel_id, size_threshold_mb, item, audio, stop_event):
        br = cfg.get_settings().audio_bitrate
        ck = cfg.cookies_path.read_text(encoding="utf-8")
        observed_per_track.append((item.row_number, br, "NEW_COOKIE" if "NEW_COOKIE" in ck else "OLD"))
        from app.telegram_sender import SendResult
        return SendResult(target_channel="main", chat_id=main_channel_id, message_id=item.row_number, file_size_bytes=60)

    worker = JobWorker(cfg, db, downloader_fn=mock_dl, sender_fn=mock_send)
    app = create_app(config_manager=cfg, db=db, worker=worker)
    client = TestClient(app)
    assert client.post("/api/login", json={"password": "secret"}).status_code == 200

    assert client.post("/api/job/start", json={"start_row": 1, "end_row": 4}).status_code == 200
    assert track1_started.wait(timeout=3.0)

    # Pause while track 1 is running (track 2 may already be pre-fetched with OLD_COOKIE!)
    assert client.post("/api/job/pause").status_code == 200
    allow_track1_finish.set()
    time.sleep(0.3)

    # Upload fresh cookies and update bitrate + workers while paused
    assert client.post(
        "/api/upload-cookies",
        files={"file": ("cookies.txt", b"# Netscape HTTP Cookie File\n.youtube.com\tTRUE\t/\tTRUE\t0\tSID\tNEW_COOKIE\n", "text/plain")},
    ).status_code == 200
    assert client.post("/api/config", json={"audio_bitrate": "320", "download_workers": 3}).status_code == 200

    assert client.post("/api/job/resume").status_code == 200
    worker.wait_until_idle(timeout=10.0)

    # Track 2 (even though it failed/prefetched with OLD_COOKIE before pause) and Tracks 3-4 all succeed with NEW_COOKIE and 320kbps!
    assert sorted(r[0] for r in observed_per_track) == [1, 2, 3, 4]
    assert all(r[1] == "320" and r[2] == "NEW_COOKIE" for r in observed_per_track if r[0] >= 2)
    assert db.get_summary_counts()["failed_total"] == 0
    db.close()


def test_saved_artist_queue_persists_and_resumes_after_full_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("ADMIN_PASSWORD", "secret")
    cfg = ConfigManager(data_dir=tmp_path / "data", temp_dir=tmp_path / "tmp")
    cfg.update_settings(
        telegram_bot_token="123:ABC",
        main_channel_id="@main",
        download_workers=1,
        delay_seconds=0.5,
    )
    db = StateDB(cfg.db_path)

    sent_titles: list[str] = []
    track2_started = threading.Event()
    allow_track2 = threading.Event()
    fetch_calls = 0

    def mock_artist_fetcher(artists: list[str], *, recent_days: int | None = None):
        nonlocal fetch_calls
        fetch_calls += 1
        if fetch_calls > 1:
            raise AssertionError("Should not re-fetch artist API when resuming saved queue!")
        return ArtistDiscoveryResult(
            tracks=[
                _sample_item(1, "deezer:track:1", "Song Alpha", "Fadaei"),
                _sample_item(2, "deezer:track:2", "Song Beta", "Fadaei"),
                _sample_item(3, "deezer:track:3", "Song Gamma", "Fadaei"),
            ],
            artist_errors=[],
        )

    def mock_dl(item: TrackItem, *, temp_root: Path, bitrate: str, cookies_path):
        if item.track_name == "Song Beta" and not allow_track2.is_set():
            track2_started.set()
            # Sleep briefly so stop() hits before Song Beta finishes
            for _ in range(30):
                if allow_track2.is_set():
                    break
                time.sleep(0.05)
        wd = temp_root / f"sq_{item.row_number}"
        wd.mkdir(parents=True, exist_ok=True)
        mp3 = wd / "a.mp3"
        mp3.write_bytes(b"MP3" * 20)
        return DownloadedAudio(
            work_dir=wd,
            mp3_path=mp3,
            thumbnail_path=None,
            file_size_bytes=60,
            duration_seconds=180,
            source_url="https://youtube.com/watch?v=1",
            matched_title=item.track_name,
        )

    def mock_send(*, bot_token, main_channel_id, large_channel_id, size_threshold_mb, item, audio, stop_event):
        sent_titles.append(item.track_name)
        from app.telegram_sender import SendResult
        return SendResult(target_channel="main", chat_id=main_channel_id, message_id=item.row_number, file_size_bytes=60)

    worker = JobWorker(cfg, db, downloader_fn=mock_dl, sender_fn=mock_send)
    app = create_app(
        config_manager=cfg,
        db=db,
        worker=worker,
        artist_fetcher_fn=mock_artist_fetcher,
    )
    client = TestClient(app)
    assert client.post("/api/login", json={"password": "secret"}).status_code == 200

    # Discover and start
    assert client.post(
        "/api/artists/start",
        json={"artists": ["Fadaei"], "exclude_backup": True, "skip_sent": True},
    ).status_code == 200
    assert cfg.artist_queue_path.exists()

    # Wait until Song Alpha is sent and Song Beta is downloading, then Stop completely
    assert track2_started.wait(timeout=5.0)
    assert client.post("/api/job/stop").status_code == 200
    allow_track2.set()
    worker.wait_until_idle(timeout=5.0)
    assert sent_titles == ["Song Alpha"]

    # Saved queue reports 1 sent, 2 remaining
    q = client.get("/api/artists/queue").json()
    assert q["exists"] is True
    assert q["total_found"] == 3
    assert q["skipped_already_sent"] == 1
    assert q["ready_count"] == 2

    # Resume saved queue without calling artist_fetcher_fn again
    assert client.post("/api/artists/queue/resume", json={}).status_code == 200
    worker.wait_until_idle(timeout=10.0)
    assert sent_titles == ["Song Alpha", "Song Beta", "Song Gamma"]
    assert fetch_calls == 1

    # Delete saved queue
    assert client.delete("/api/artists/queue").status_code == 200
    assert client.get("/api/artists/queue").json()["exists"] is False
    db.close()


def test_fast_tracks_not_blocked_by_slow_head_track(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("ADMIN_PASSWORD", "secret")
    cfg = ConfigManager(data_dir=tmp_path / "data", temp_dir=tmp_path / "tmp")
    cfg.update_settings(
        telegram_bot_token="123:ABC",
        main_channel_id="@main",
        download_workers=3,
        delay_seconds=0.5,
    )
    csv_bytes = (
        "Track URI,Track Name,Artist Name(s),Album Name,Release Date,Duration (ms),ISRC\n"
        + "\n".join(
            f"spotify:track:{i},Track {i},Artist {i},Alb,2024-01-01,180000,IS{i}"
            for i in range(1, 4)
        )
    ).encode("utf-8")
    cfg.csv_path.write_bytes(csv_bytes)
    db = StateDB(cfg.db_path)

    sent_order: list[int] = []

    def mock_dl(item: TrackItem, *, temp_root: Path, bitrate: str, cookies_path):
        if item.row_number == 1:
            time.sleep(0.6)  # Track 1 is slow
        else:
            time.sleep(0.02)  # Tracks 2 and 3 finish quickly
        wd = temp_root / f"f_{item.row_number}"
        wd.mkdir(parents=True, exist_ok=True)
        mp3 = wd / "a.mp3"
        mp3.write_bytes(b"MP3" * 20)
        return DownloadedAudio(
            work_dir=wd,
            mp3_path=mp3,
            thumbnail_path=None,
            file_size_bytes=60,
            duration_seconds=180,
            source_url="https://youtube.com/watch?v=1",
            matched_title=item.track_name,
        )

    def mock_send(*, bot_token, main_channel_id, large_channel_id, size_threshold_mb, item, audio, stop_event):
        sent_order.append(item.row_number)
        from app.telegram_sender import SendResult
        return SendResult(target_channel="main", chat_id=main_channel_id, message_id=item.row_number, file_size_bytes=60)

    worker = JobWorker(cfg, db, downloader_fn=mock_dl, sender_fn=mock_send)
    app = create_app(config_manager=cfg, db=db, worker=worker)
    client = TestClient(app)
    assert client.post("/api/login", json={"password": "secret"}).status_code == 200
    assert client.post("/api/job/start", json={"start_row": 1, "end_row": 3}).status_code == 200
    worker.wait_until_idle(timeout=10.0)

    # Fast tracks 2 & 3 must be sent BEFORE slow track 1
    assert set(sent_order) == {1, 2, 3}
    assert sent_order[-1] == 1
    db.close()


def test_two_bot_round_robin_and_floodwait_failover(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from app.telegram_sender import SendResult, TelegramFloodWaitError

    monkeypatch.setenv("ADMIN_PASSWORD", "secret")
    cfg = ConfigManager(data_dir=tmp_path / "data", temp_dir=tmp_path / "tmp")
    cfg.update_settings(
        main_channel_id="@main",
        download_workers=1,
        delay_seconds=0.5,
    )
    csv_bytes = (
        "Track URI,Track Name,Artist Name(s),Album Name,Release Date,Duration (ms),ISRC\n"
        + "\n".join(
            f"spotify:track:{i},Track {i},Artist {i},Alb,2024-01-01,180000,IS{i}"
            for i in range(1, 5)
        )
    ).encode("utf-8")
    cfg.csv_path.write_bytes(csv_bytes)
    db = StateDB(cfg.db_path)

    used_tokens: list[str] = []
    flood_once = True

    def mock_dl(item: TrackItem, *, temp_root: Path, bitrate: str, cookies_path):
        wd = temp_root / f"tb_{item.row_number}"
        wd.mkdir(parents=True, exist_ok=True)
        mp3 = wd / "a.mp3"
        mp3.write_bytes(b"MP3" * 20)
        return DownloadedAudio(
            work_dir=wd,
            mp3_path=mp3,
            thumbnail_path=None,
            file_size_bytes=60,
            duration_seconds=180,
            source_url="https://youtube.com/watch?v=1",
            matched_title=item.track_name,
        )

    def mock_send(*, bot_token, main_channel_id, large_channel_id, size_threshold_mb, item, audio, stop_event):
        nonlocal flood_once
        if bot_token == "111:BOT1" and item.row_number == 3 and flood_once:
            flood_once = False
            raise TelegramFloodWaitError(30.0, "Too Many Requests: retry after 28")
        used_tokens.append(bot_token)
        return SendResult(target_channel="main", chat_id=main_channel_id, message_id=item.row_number, file_size_bytes=60)

    worker = JobWorker(cfg, db, downloader_fn=mock_dl, sender_fn=mock_send)
    app = create_app(config_manager=cfg, db=db, worker=worker)
    client = TestClient(app)
    assert client.post("/api/login", json={"password": "secret"}).status_code == 200

    # Configure 2 bots via API
    r = client.post(
        "/api/config",
        json={"telegram_bot_token": "111:BOT1", "telegram_bot_token_2": "222:BOT2"},
    )
    assert r.status_code == 200
    assert r.json()["has_bot_token"] is True
    assert r.json()["has_bot_token_2"] is True
    assert r.json()["bot_count"] == 2

    assert client.post("/api/job/start", json={"start_row": 1, "end_row": 4}).status_code == 200
    worker.wait_until_idle(timeout=10.0)

    # Track 1 -> BOT1, Track 2 -> BOT2, Track 3 -> BOT1 hit FloodWait -> failed over to BOT2, Track 4 -> BOT1 (next RR after BOT2; BOT1 cooldown? Wait: BOT1 had 30s cooldown so Track 4 also uses BOT2!)
    assert len(used_tokens) == 4
    assert used_tokens[0] == "111:BOT1"
    assert used_tokens[1] == "222:BOT2"
    assert used_tokens[2] == "222:BOT2"  # Failover from BOT1 FloodWait
    assert db.get_summary_counts()["sent_total"] == 4

    # Clear bot 2
    r2 = client.post("/api/config", json={"clear_bot_token_2": True})
    assert r2.status_code == 200
    assert r2.json()["has_bot_token_2"] is False
    assert r2.json()["bot_count"] == 1
    db.close()


def test_error_alerts_sent_only_to_admin_pv_via_bot1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("ADMIN_PASSWORD", "secret")
    cfg = ConfigManager(data_dir=tmp_path / "data", temp_dir=tmp_path / "tmp")
    cfg.update_settings(
        telegram_bot_token="111:BOT1",
        telegram_bot_token_2="222:BOT2",
        main_channel_id="@main",
        admin_chat_id="987654321",
        download_workers=1,
        delay_seconds=0.5,
    )
    csv_bytes = (
        "Track URI,Track Name,Artist Name(s),Album Name,Release Date,Duration (ms),ISRC\n"
        'spotify:track:1,Broken Track,Artist 1,Alb,2024-01-01,180000,IS1\n'
    ).encode("utf-8")
    cfg.csv_path.write_bytes(csv_bytes)
    db = StateDB(cfg.db_path)

    alerts: list[tuple[str, str, str]] = []

    def mock_dl(item: TrackItem, *, temp_root: Path, bitrate: str, cookies_path):
        raise DownloadError("No matching audio found on YouTube.")

    def mock_alert(bot_token: str, chat_id: str, text: str):
        alerts.append((bot_token, chat_id, text))
        return True, "ok"

    worker = JobWorker(cfg, db, downloader_fn=mock_dl, alert_fn=mock_alert)
    app = create_app(config_manager=cfg, db=db, worker=worker)
    client = TestClient(app)
    assert client.post("/api/login", json={"password": "secret"}).status_code == 200

    assert client.post("/api/job/start", json={"start_row": 1, "end_row": 1}).status_code == 200
    worker.wait_until_idle(timeout=5.0)

    assert len(alerts) == 1
    assert alerts[0][0] == "111:BOT1"
    assert alerts[0][1] == "987654321"
    assert "Broken Track" in alerts[0][2]
    db.close()


def test_three_bots_upload_in_parallel_independently(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from app.telegram_sender import SendResult

    monkeypatch.setenv("ADMIN_PASSWORD", "secret")
    cfg = ConfigManager(data_dir=tmp_path / "data", temp_dir=tmp_path / "tmp")
    cfg.update_settings(
        telegram_bot_token="111:BOT1",
        telegram_bot_token_2="222:BOT2",
        telegram_bot_token_3="333:BOT3",
        main_channel_id="@main",
        download_workers=3,
        delay_seconds=0.5,
    )
    csv_bytes = (
        "Track URI,Track Name,Artist Name(s),Album Name,Release Date,Duration (ms),ISRC\n"
        + "\n".join(
            f"spotify:track:{i},Track {i},Artist {i},Alb,2024-01-01,180000,IS{i}"
            for i in range(1, 4)
        )
    ).encode("utf-8")
    cfg.csv_path.write_bytes(csv_bytes)
    db = StateDB(cfg.db_path)

    send_lock = threading.Lock()
    active_uploads = 0
    max_concurrent_uploads = 0
    bots_used: list[str] = []

    def mock_dl(item: TrackItem, *, temp_root: Path, bitrate: str, cookies_path):
        wd = temp_root / f"p3_{item.row_number}"
        wd.mkdir(parents=True, exist_ok=True)
        m4a = wd / "a.m4a"
        m4a.write_bytes(b"M4A" * 20)
        return DownloadedAudio(
            work_dir=wd,
            mp3_path=m4a,
            thumbnail_path=None,
            file_size_bytes=60,
            duration_seconds=180,
            source_url="https://youtube.com/watch?v=1",
            matched_title=item.track_name,
            mime_type="audio/mp4",
            file_ext=".m4a",
        )

    def mock_send(*, bot_token, main_channel_id, large_channel_id, size_threshold_mb, item, audio, stop_event):
        nonlocal active_uploads, max_concurrent_uploads
        with send_lock:
            active_uploads += 1
            max_concurrent_uploads = max(max_concurrent_uploads, active_uploads)
            bots_used.append(bot_token)
        try:
            time.sleep(0.25)
            return SendResult(target_channel="main", chat_id=main_channel_id, message_id=item.row_number, file_size_bytes=60)
        finally:
            with send_lock:
                active_uploads -= 1

    worker = JobWorker(cfg, db, downloader_fn=mock_dl, sender_fn=mock_send)
    app = create_app(config_manager=cfg, db=db, worker=worker)
    client = TestClient(app)
    assert client.post("/api/login", json={"password": "secret"}).status_code == 200

    t0 = time.monotonic()
    assert client.post("/api/job/start", json={"start_row": 1, "end_row": 3}).status_code == 200
    worker.wait_until_idle(timeout=10.0)
    elapsed = time.monotonic() - t0

    # All 3 bots ran simultaneously (max_concurrent_uploads >= 2) and finished well under 1.0s
    assert sorted(bots_used) == ["111:BOT1", "222:BOT2", "333:BOT3"]
    assert max_concurrent_uploads >= 2
    assert elapsed < 1.1
    assert db.get_summary_counts()["sent_total"] == 3
    db.close()


def test_multi_cookie_pool_auto_failover_without_losing_track(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from app.telegram_sender import SendResult

    monkeypatch.setenv("ADMIN_PASSWORD", "secret")
    cfg = ConfigManager(data_dir=tmp_path / "data", temp_dir=tmp_path / "tmp")
    cfg.update_settings(
        telegram_bot_token="111:BOT1",
        main_channel_id="@main",
        admin_chat_id="987654321",
        download_workers=1,
        delay_seconds=0.5,
    )
    cfg.get_cookie_slot_path(1).write_text("# Netscape HTTP Cookie File\n.youtube.com\tTRUE\t/\tTRUE\t0\tSID\tCOOKIE_1\n", encoding="utf-8")
    cfg.get_cookie_slot_path(2).write_text("# Netscape HTTP Cookie File\n.youtube.com\tTRUE\t/\tTRUE\t0\tSID\tCOOKIE_2\n", encoding="utf-8")

    csv_bytes = (
        "Track URI,Track Name,Artist Name(s),Album Name,Release Date,Duration (ms),ISRC\n"
        'spotify:track:1,Track 1,Artist 1,Alb,2024-01-01,180000,IS1\n'
        'spotify:track:2,Track 2,Artist 2,Alb,2024-01-01,180000,IS2\n'
    ).encode("utf-8")
    cfg.csv_path.write_bytes(csv_bytes)
    db = StateDB(cfg.db_path)

    alerts: list[str] = []

    def mock_dl(item: TrackItem, *, temp_root: Path, bitrate: str, cookies_path):
        txt = cookies_path.read_text(encoding="utf-8") if cookies_path else ""
        if "COOKIE_1" in txt:
            raise DownloadError("ERROR: [youtube] xyz: Sign in to confirm you're not a bot.")
        wd = temp_root / f"mc_{item.row_number}"
        wd.mkdir(parents=True, exist_ok=True)
        m4a = wd / "a.m4a"
        m4a.write_bytes(b"M4A" * 20)
        return DownloadedAudio(
            work_dir=wd,
            mp3_path=m4a,
            thumbnail_path=None,
            file_size_bytes=60,
            duration_seconds=180,
            source_url="https://youtube.com/watch?v=1",
            matched_title=item.track_name,
            mime_type="audio/mp4",
            file_ext=".m4a",
        )

    def mock_send(*, bot_token, main_channel_id, large_channel_id, size_threshold_mb, item, audio, stop_event):
        return SendResult(target_channel="main", chat_id=main_channel_id, message_id=item.row_number, file_size_bytes=60)

    def mock_alert(bot_token: str, chat_id: str, text: str):
        alerts.append(text)
        return True, "ok"

    worker = JobWorker(cfg, db, downloader_fn=mock_dl, sender_fn=mock_send, alert_fn=mock_alert)
    app = create_app(config_manager=cfg, db=db, worker=worker)
    client = TestClient(app)
    assert client.post("/api/login", json={"password": "secret"}).status_code == 200

    assert client.post("/api/job/start", json={"start_row": 1, "end_row": 2}).status_code == 200
    worker.wait_until_idle(timeout=10.0)

    # Both tracks succeeded by failing over from COOKIE_1 -> COOKIE_2, and admin was notified
    assert db.get_summary_counts()["sent_total"] == 2
    assert db.get_summary_counts()["failed_total"] == 0
    assert any("کوکی" in a for a in alerts)
    assert worker.get_expired_cookie_slots() == [1]
    db.close()


def test_direct_m4a_skips_thumbnail_download_when_cover_fetched(tmp_path: Path):
    from app.downloader import download_and_prepare_track

    observed_opts: list[dict] = []

    class FakeYDL:
        def __init__(self, opts):
            observed_opts.append(dict(opts))
            self._outtmpl = opts.get("outtmpl", "")

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def extract_info(self, q, download=False):
            return {"entries": [{"id": "vid1", "title": "Song", "duration": 240, "channel": "Artist - Topic"}]}

        def download(self, urls):
            out = Path(self._outtmpl.replace("%(ext)s", "m4a"))
            out.write_bytes(b"\x00\x00\x00\x18ftypM4A ")

    item = TrackItem(
        row_number=1,
        track_uri="deezer:track:1",
        track_id="",
        track_name="Test Song",
        artist_names="Test Artist",
        album_name="Test Album",
        release_date="2026-01-01",
        duration_ms=240000,
        isrc="",
        raw_row={},
        cover_url="https://example.com/cover.jpg",
    )

    with (
        patch("app.downloader.yt_dlp.YoutubeDL", FakeYDL),
        patch("app.downloader._fetch_cover_from_url", return_value=True),
        patch("app.downloader._prepare_cover_images", return_value=(None, None)),
        patch("app.downloader._tag_m4a", return_value=240),
    ):
        res = download_and_prepare_track(item, temp_root=tmp_path, bitrate="m4a")
        try:
            assert res.file_ext == ".m4a"
            assert res.mime_type == "audio/mp4"
            dl_opts = observed_opts[1]
            assert dl_opts["writethumbnail"] is False
            assert "postprocessors" not in dl_opts
        finally:
            res.cleanup()


def test_custom_blocked_keywords_filter_csv_artists_and_youtube(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from app.csv_parser import find_blocked_keyword, parse_blocked_keywords
    from app.telegram_sender import SendResult

    kws = parse_blocked_keywords("mix, remix, slowed, ریمیکس")
    assert find_blocked_keyword("Song (Remix)", kws) == "remix"
    assert find_blocked_keyword("DJ Mix 2026", kws) == "mix"
    assert find_blocked_keyword("آهنگ ریمیکس جدید", kws) == "ریمیکس"
    # Word-boundary prevents false positive on "Six" or "Maximize"
    assert find_blocked_keyword("Maximize", kws) is None

    # YouTube candidate scoring uses custom blocked_keywords
    item = _sample_item(name="Blue Jeans", artist="Lana Del Rey", dur_ms=209000)
    assert _score_candidate(
        {"id": "x", "title": "Blue Jeans (Slowed)", "duration": 209, "channel": "Ch"},
        item,
        blocked_keywords=kws,
    ) is None

    monkeypatch.setenv("ADMIN_PASSWORD", "secret")
    cfg = ConfigManager(data_dir=tmp_path / "data", temp_dir=tmp_path / "tmp")
    cfg.update_settings(telegram_bot_token="111:BOT1", main_channel_id="@main", delay_seconds=0.5)
    db = StateDB(cfg.db_path)

    sent_titles: list[str] = []

    def mock_dl(item: TrackItem, *, temp_root: Path, bitrate: str, cookies_path):
        wd = temp_root / f"kw_{item.row_number}"
        wd.mkdir(parents=True, exist_ok=True)
        m4a = wd / "a.m4a"
        m4a.write_bytes(b"M4A" * 10)
        return DownloadedAudio(
            work_dir=wd,
            mp3_path=m4a,
            thumbnail_path=None,
            file_size_bytes=30,
            duration_seconds=180,
            source_url="https://youtube.com/watch?v=1",
            matched_title=item.track_name,
            mime_type="audio/mp4",
            file_ext=".m4a",
        )

    def mock_send(*, bot_token, main_channel_id, large_channel_id, size_threshold_mb, item, audio, stop_event):
        sent_titles.append(item.track_name)
        return SendResult(target_channel="main", chat_id=main_channel_id, message_id=item.row_number, file_size_bytes=30)

    def mock_artist_fetcher(artists: list[str], *, recent_days: int | None = None):
        return ArtistDiscoveryResult(
            tracks=[
                _sample_item(1, "dz:1", "Clean Original Song", "Fadaei"),
                _sample_item(2, "dz:2", "Clean Original Song (Remix)", "Fadaei"),
                _sample_item(3, "dz:3", "Club Mix 2026", "Fadaei"),
                _sample_item(4, "dz:4", "آهنگ ریمیکس", "Fadaei"),
            ],
            artist_errors=[],
        )

    worker = JobWorker(cfg, db, downloader_fn=mock_dl, sender_fn=mock_send)
    app = create_app(config_manager=cfg, db=db, worker=worker, artist_fetcher_fn=mock_artist_fetcher)
    client = TestClient(app)
    assert client.post("/api/login", json={"password": "secret"}).status_code == 200

    r = client.post("/api/config", json={"blocked_keywords": "mix, remix, slowed, ریمیکس"})
    assert r.status_code == 200
    assert "ریمیکس" in r.json()["blocked_keywords"]

    disc = client.post(
        "/api/artists/discover",
        json={"artists": ["Fadaei"], "exclude_keywords": True},
    ).json()
    assert disc["total_found"] == 4
    assert disc["skipped_by_keywords"] == 3
    assert disc["ready_count"] == 1
    assert disc["tracks"][1]["status"] == "blocked_keyword"

    assert client.post(
        "/api/artists/start",
        json={"artists": ["Fadaei"], "exclude_keywords": True},
    ).status_code == 200
    worker.wait_until_idle(timeout=5.0)
    assert sent_titles == ["Clean Original Song"]
    db.close()


def test_artist_id_cache_and_async_discovery_auto_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from datetime import datetime, timedelta, timezone

    from app.telegram_sender import SendResult

    today = datetime.now(timezone.utc).date()
    recent_date = (today - timedelta(days=2)).isoformat()
    old_date = (today - timedelta(days=90)).isoformat()

    search_calls = 0

    class FakeDeezerCachedClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def close(self):
            pass

        def get(self, url, params=None):
            nonlocal search_calls
            req = httpx.Request("GET", url)
            if "/search/artist" in url:
                search_calls += 1
                return httpx.Response(200, request=req, json={"data": [{"id": 88, "name": "Hoomaan", "nb_fan": 1000}]})
            if "/artist/88/albums" in url:
                return httpx.Response(
                    200,
                    request=req,
                    json={
                        "data": [
                            {"id": 20, "title": "Fresh Single", "release_date": recent_date, "record_type": "single"},
                            {"id": 21, "title": "Old Album", "release_date": old_date, "record_type": "album"},
                        ],
                        "next": "https://api.deezer.com/artist/88/albums?index=25",  # Must NOT be fetched due to early stop!
                    },
                )
            if "/album/20/tracks" in url:
                return httpx.Response(
                    200,
                    request=req,
                    json={"data": [{"id": 2001, "title": "Fresh Track", "duration": 200, "artist": {"name": "Hoomaan"}}]},
                )
            raise AssertionError(f"Unexpected paginated call: {url}")

    cache_file = tmp_path / "artist_id_cache.json"
    with patch("app.artist_fetcher.httpx.Client", FakeDeezerCachedClient):
        r1 = fetch_artists_tracks(["Hoomaan"], recent_days=15, cache_path=cache_file)
        assert len(r1.tracks) == 1
        assert search_calls == 1
        # Second scan uses cache and skips /search/artist completely!
        r2 = fetch_artists_tracks(["Hoomaan"], recent_days=15, cache_path=cache_file)
        assert len(r2.tracks) == 1
        assert search_calls == 1

    # Now test async background discovery + auto_start via API
    monkeypatch.setenv("ADMIN_PASSWORD", "secret")
    cfg = ConfigManager(data_dir=tmp_path / "data", temp_dir=tmp_path / "tmp")
    cfg.update_settings(telegram_bot_token="111:BOT1", main_channel_id="@main", delay_seconds=0.5)
    db = StateDB(cfg.db_path)

    sent_titles: list[str] = []

    def mock_dl(item: TrackItem, *, temp_root: Path, bitrate: str, cookies_path):
        wd = temp_root / f"ad_{item.row_number}"
        wd.mkdir(parents=True, exist_ok=True)
        m4a = wd / "a.m4a"
        m4a.write_bytes(b"M4A" * 10)
        return DownloadedAudio(
            work_dir=wd,
            mp3_path=m4a,
            thumbnail_path=None,
            file_size_bytes=30,
            duration_seconds=180,
            source_url="https://youtube.com/watch?v=1",
            matched_title=item.track_name,
            mime_type="audio/mp4",
            file_ext=".m4a",
        )

    def mock_send(*, bot_token, main_channel_id, large_channel_id, size_threshold_mb, item, audio, stop_event):
        sent_titles.append(item.track_name)
        return SendResult(target_channel="main", chat_id=main_channel_id, message_id=1, file_size_bytes=30)

    def mock_artist_fetcher(artists: list[str], *, recent_days: int | None = None):
        return ArtistDiscoveryResult(
            tracks=[_sample_item(1, "dz:99", "Async Recent Song", "Hoomaan")],
            artist_errors=[],
        )

    worker = JobWorker(cfg, db, downloader_fn=mock_dl, sender_fn=mock_send)
    app = create_app(config_manager=cfg, db=db, worker=worker, artist_fetcher_fn=mock_artist_fetcher)
    client = TestClient(app)
    assert client.post("/api/login", json={"password": "secret"}).status_code == 200

    st = client.post(
        "/api/artists/discover/start",
        json={"artists": ["Hoomaan"], "recent_days": 15, "auto_start": True},
    )
    assert st.status_code == 200

    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        cur = client.get("/api/artists/discover/status").json()
        if cur["state"] == "done":
            break
        time.sleep(0.05)

    final_disc = client.get("/api/artists/discover/status").json()
    assert final_disc["state"] == "done"
    assert final_disc["auto_started"] is True
    worker.wait_until_idle(timeout=5.0)
    assert sent_titles == ["Async Recent Song"]
    db.close()


def test_small_batch_artist_discovery_falls_back_to_itunes_on_deezer_error(
    monkeypatch: pytest.MonkeyPatch,
):
    from app import artist_fetcher

    def fail_deezer(*args, **kwargs):
        raise artist_fetcher.ArtistFetchError("Deezer API rate limit exceeded")

    def fake_itunes(name: str, **kwargs):
        return [_sample_item(1, f"itunes:{name}", f"{name} Song", name)]

    monkeypatch.setattr(artist_fetcher, "_fetch_deezer_artist_tracks", fail_deezer)
    monkeypatch.setattr(artist_fetcher, "_fetch_itunes_artist_tracks", fake_itunes)

    res = artist_fetcher.fetch_artists_tracks(["Fadaei", "Shayea"], recent_days=None)
    assert res.artist_errors == []
    assert [t.track_name for t in res.tracks] == ["Shayea Song", "Fadaei Song"] or {
        t.track_name for t in res.tracks
    } == {"Fadaei Song", "Shayea Song"}
