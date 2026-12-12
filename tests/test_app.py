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


def test_parse_real_liked_songs_csv():
    assert REAL_CSV.exists(), "Liked_Songs.csv missing in workspace"
    tracks = parse_csv_file(REAL_CSV)
    assert len(tracks) == 1966
    assert tracks[0].row_number == 1
    assert tracks[0].track_name == "Taskhir"
    assert tracks[0].artist_names == "Fadaei"
    assert tracks[-1].row_number == 1966

    # Split 1..1000 and 1001..1966
    first_half = filter_tracks(tracks, start_row=1, end_row=1000)
    second_half = filter_tracks(tracks, start_row=1001, end_row=1966)
    assert len(first_half.to_process) == 1000
    assert len(second_half.to_process) == 966

    # Skip already sent and apply limit after skipping
    sent = {t.track_uri for t in tracks[:50]}
    limited = filter_tracks(tracks, start_row=1, end_row=1000, limit=100, skip_uris=sent)
    assert limited.matched_range_search == 1000
    assert limited.skipped_already_sent == 50
    assert len(limited.to_process) == 100
    assert limited.to_process[0].row_number == 51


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
        {"id": "official", "title": "Lana Del Rey - Blue Jeans (Official Audio)", "duration": 209, "channel": "Lana Del Rey - Topic"},
    ]
    best = _pick_best_candidate(entries, item)
    assert best is not None
    assert best["id"] == "official"
    assert _score_candidate(entries[0], item) is None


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
    assert sent_records == [(1, "main"), (3, "large")]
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

    # Sent in strict CSV order and spaced by >= ~0.5s
    assert sent_rows == [1, 2, 3, 4, 5, 6]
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
