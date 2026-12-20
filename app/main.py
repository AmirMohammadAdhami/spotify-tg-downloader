"""FastAPI server and REST API for the Spotify-to-Telegram Web GUI."""

from __future__ import annotations

import base64
import csv
import hashlib
import hmac
import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Callable

from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, Response, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
import httpx
from pydantic import BaseModel, Field

from app.artist_fetcher import ArtistDiscoveryResult, fetch_artists_tracks
from app.backup_matcher import BackupIndex, parse_backup_csv_bytes, parse_backup_csv_file
from app.config import ConfigManager
from app.csv_parser import (
    TrackItem,
    filter_tracks,
    find_blocked_keyword,
    parse_csv_bytes,
    parse_csv_file,
)
from app.db import StateDB
from app.telegram_sender import TelegramConfigError, test_telegram_setup
from app.worker import JobFilterOptions, JobWorker

SESSION_COOKIE_NAME = "st_session"
SESSION_TTL_SECONDS = 7 * 24 * 3600
STATIC_INDEX = Path(__file__).parent / "static" / "index.html"


class LoginRequest(BaseModel):
    password: str


class ConfigUpdateRequest(BaseModel):
    telegram_bot_token: str | None = None
    clear_bot_token: bool = False
    telegram_bot_token_2: str | None = None
    clear_bot_token_2: bool = False
    telegram_bot_token_3: str | None = None
    clear_bot_token_3: bool = False
    main_channel_id: str | None = None
    large_channel_id: str | None = None
    admin_chat_id: str | None = None
    audio_bitrate: str | None = None
    delay_seconds: float | None = Field(default=None, ge=0.5, le=60.0)
    size_threshold_mb: float | None = Field(default=None, ge=1.0, le=48.0)
    download_workers: int | None = Field(default=None, ge=1, le=6)
    cookies_enabled: bool | None = None
    blocked_keywords: str | None = None


class TelegramTestRequest(BaseModel):
    telegram_bot_token: str | None = None
    telegram_bot_token_2: str | None = None
    telegram_bot_token_3: str | None = None
    main_channel_id: str | None = None
    large_channel_id: str | None = None
    admin_chat_id: str | None = None


class StartJobRequest(BaseModel):
    start_row: int | None = Field(default=None, ge=1)
    end_row: int | None = Field(default=None, ge=1)
    limit: int | None = Field(default=None, ge=1)
    search: str = ""
    skip_sent: bool = True
    exclude_backup: bool = True
    exclude_keywords: bool = True


class RetryFailedRequest(BaseModel):
    limit: int | None = Field(default=None, ge=1)


class ArtistDiscoverRequest(BaseModel):
    artists: list[str] = Field(default_factory=list)
    recent_days: int | None = Field(default=None, ge=1, le=3650)
    exclude_backup: bool = True
    skip_sent: bool = True
    exclude_keywords: bool = True


class ArtistStartRequest(ArtistDiscoverRequest):
    limit: int | None = Field(default=None, ge=1)


class ArtistAsyncDiscoverRequest(ArtistStartRequest):
    auto_start: bool = False


def _sign_token(secret: str, exp: int) -> str:
    payload = base64.urlsafe_b64encode(json.dumps({"exp": exp}).encode("utf-8")).decode("ascii")
    sig = hmac.new(secret.encode("utf-8"), payload.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{payload}.{sig}"


def _verify_token(secret: str, token: str | None) -> bool:
    if not token or "." not in token:
        return False
    payload, sig = token.rsplit(".", 1)
    expected = hmac.new(secret.encode("utf-8"), payload.encode("utf-8"), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(sig, expected):
        return False
    try:
        data = json.loads(base64.urlsafe_b64decode(payload.encode("ascii")).decode("utf-8"))
        return int(data.get("exp", 0)) > int(time.time())
    except Exception:
        return False


def create_app(
    *,
    config_manager: ConfigManager | None = None,
    db: StateDB | None = None,
    worker: JobWorker | None = None,
    artist_fetcher_fn: Callable[..., ArtistDiscoveryResult] = fetch_artists_tracks,
) -> FastAPI:
    cfg = config_manager or ConfigManager()
    state_db = db or StateDB(cfg.db_path)
    job_worker = worker or JobWorker(cfg, state_db)
    session_secret = cfg.get_session_secret()

    app = FastAPI(title="Spotify to Telegram Downloader", version="1.0.0")
    app.state.config = cfg
    app.state.db = state_db
    app.state.worker = job_worker
    app.state.last_artist_discovery = None

    disc_lock = threading.Lock()
    disc_stop_event = threading.Event()
    disc_thread: threading.Thread | None = None
    disc_state: dict[str, Any] = {
        "state": "idle",  # idle | running | stopping | done | error
        "total_artists": 0,
        "done_artists": 0,
        "current_artist": "",
        "raw_found": 0,
        "percent": 0.0,
        "error": "",
        "auto_started": False,
        "result": None,
    }

    def require_auth(request: Request) -> None:
        cookie = request.cookies.get(SESSION_COOKIE_NAME)
        if not _verify_token(session_secret, cookie):
            raise HTTPException(status_code=401, detail="Unauthorized")

    def _csv_count() -> int:
        if not cfg.csv_path.exists():
            return 0
        try:
            return len(parse_csv_file(cfg.csv_path))
        except Exception:
            return 0

    def _load_backup_index() -> BackupIndex | None:
        if not cfg.backup_csv_path.exists():
            return None
        try:
            return parse_backup_csv_file(cfg.backup_csv_path)
        except Exception:
            return None

    def _seed_csv_path() -> Path | None:
        seed_env = os.environ.get("SEED_CSV_PATH", "").strip()
        candidates = [Path(seed_env)] if seed_env else []
        candidates.append(Path("./Liked_Songs.csv"))
        for c in candidates:
            if c.is_file():
                return c
        return None

    @app.get("/", response_class=HTMLResponse)
    def serve_ui() -> HTMLResponse:
        if not STATIC_INDEX.exists():
            return HTMLResponse("<h1>UI missing</h1>", status_code=500)
        return HTMLResponse(STATIC_INDEX.read_text(encoding="utf-8"))

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/auth/status")
    def auth_status(request: Request) -> dict[str, Any]:
        cookie = request.cookies.get(SESSION_COOKIE_NAME)
        return {
            "authenticated": _verify_token(session_secret, cookie),
            "is_default_password": cfg.is_default_password(),
        }

    @app.post("/api/login")
    def login(body: LoginRequest, response: Response) -> dict[str, Any]:
        expected_pw = cfg.get_admin_password()
        if not hmac.compare_digest(body.password.encode("utf-8"), expected_pw.encode("utf-8")):
            raise HTTPException(status_code=401, detail="رمز عبور اشتباه است.")
        exp = int(time.time()) + SESSION_TTL_SECONDS
        token = _sign_token(session_secret, exp)
        response.set_cookie(
            key=SESSION_COOKIE_NAME,
            value=token,
            httponly=True,
            samesite="lax",
            max_age=SESSION_TTL_SECONDS,
        )
        return {"authenticated": True, "is_default_password": cfg.is_default_password()}

    @app.post("/api/logout")
    def logout(response: Response) -> dict[str, bool]:
        response.delete_cookie(SESSION_COOKIE_NAME)
        return {"authenticated": False}

    @app.get("/api/config", dependencies=[Depends(require_auth)])
    def get_config() -> dict[str, Any]:
        settings = cfg.get_settings()
        backup_idx = _load_backup_index()
        data = settings.to_public_dict(
            cookies_exists=cfg.cookies_path.exists(),
            csv_exists=cfg.csv_path.exists(),
            backup_csv_exists=backup_idx is not None,
            cookie_slots=cfg.get_cookie_slots_status(),
        )
        data["csv_total_tracks"] = _csv_count()
        data["backup_total_tracks"] = backup_idx.total_tracks if backup_idx else 0
        data["backup_unique_artists"] = backup_idx.unique_artist_count if backup_idx else 0
        data["seed_csv_available"] = _seed_csv_path() is not None
        data["is_default_password"] = cfg.is_default_password()

        pot_url = os.environ.get("POT_PROVIDER_URL", "").strip()
        pot_ok = False
        if pot_url:
            try:
                r = httpx.get(f"{pot_url.rstrip('/')}/ping", timeout=1.0)
                pot_ok = r.status_code == 200
            except Exception:
                pot_ok = False
        data["pot_provider_configured"] = bool(pot_url)
        data["pot_provider_ok"] = pot_ok
        return data

    @app.post("/api/config", dependencies=[Depends(require_auth)])
    def update_config(body: ConfigUpdateRequest) -> dict[str, Any]:
        updated = cfg.update_settings(
            telegram_bot_token=body.telegram_bot_token,
            clear_bot_token=body.clear_bot_token,
            telegram_bot_token_2=body.telegram_bot_token_2,
            clear_bot_token_2=body.clear_bot_token_2,
            telegram_bot_token_3=body.telegram_bot_token_3,
            clear_bot_token_3=body.clear_bot_token_3,
            main_channel_id=body.main_channel_id,
            large_channel_id=body.large_channel_id,
            admin_chat_id=body.admin_chat_id,
            audio_bitrate=body.audio_bitrate,
            delay_seconds=body.delay_seconds,
            size_threshold_mb=body.size_threshold_mb,
            download_workers=body.download_workers,
            cookies_enabled=body.cookies_enabled,
            blocked_keywords=body.blocked_keywords,
        )
        state_db.add_log("INFO", "تنظیمات ذخیره شد.")
        job_worker.notify_settings_changed()
        backup_idx = _load_backup_index()
        data = updated.to_public_dict(
            cookies_exists=cfg.cookies_path.exists(),
            csv_exists=cfg.csv_path.exists(),
            backup_csv_exists=backup_idx is not None,
            cookie_slots=cfg.get_cookie_slots_status(),
        )
        data["csv_total_tracks"] = _csv_count()
        data["backup_total_tracks"] = backup_idx.total_tracks if backup_idx else 0
        data["backup_unique_artists"] = backup_idx.unique_artist_count if backup_idx else 0
        return data

    @app.post("/api/test-telegram", dependencies=[Depends(require_auth)])
    def test_telegram(body: TelegramTestRequest) -> dict[str, Any]:
        settings = cfg.get_settings()
        token1 = (body.telegram_bot_token or "").strip() or settings.telegram_bot_token
        token2 = (body.telegram_bot_token_2 or "").strip() or settings.telegram_bot_token_2
        token3 = (body.telegram_bot_token_3 or "").strip() or settings.telegram_bot_token_3
        tokens = [t for t in (token1, token2, token3) if t]
        main_id = (
            body.main_channel_id.strip()
            if body.main_channel_id is not None
            else settings.main_channel_id
        )
        large_id = (
            body.large_channel_id.strip()
            if body.large_channel_id is not None
            else settings.large_channel_id
        )
        admin_cid = (
            body.admin_chat_id.strip()
            if body.admin_chat_id is not None
            else settings.admin_chat_id
        )
        try:
            res = test_telegram_setup(
                bot_tokens=tokens,
                main_channel_id=main_id,
                large_channel_id=large_id,
                admin_chat_id=admin_cid,
            )
            return res
        except TelegramConfigError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"خطا در اتصال به تلگرام: {exc}") from exc

    @app.post("/api/upload-csv", dependencies=[Depends(require_auth)])
    async def upload_csv(file: UploadFile = File(...)) -> dict[str, Any]:
        status = job_worker.get_status()
        if status["state"] != "idle":
            raise HTTPException(
                status_code=409,
                detail="هنگام اجرای صف نمی‌توان فایل CSV جدید جایگزین کرد. ابتدا پردازش را متوقف کنید.",
            )
        content = await file.read()
        if not content:
            raise HTTPException(status_code=400, detail="فایل خالی است.")
        try:
            tracks = parse_csv_bytes(content)
        except (ValueError, csv.Error) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        tmp_path = cfg.data_dir / "current.csv.tmp"
        tmp_path.write_bytes(content)
        tmp_path.replace(cfg.csv_path)

        filename = Path(file.filename or "uploaded.csv").name
        cfg.update_settings(csv_filename=filename)
        state_db.add_log("INFO", f"فایل CSV آپلود شد: {filename} ({len(tracks)} آهنگ)")

        return {
            "csv_filename": filename,
            "total_tracks": len(tracks),
        }

    @app.post("/api/use-seed-csv", dependencies=[Depends(require_auth)])
    def use_seed_csv() -> dict[str, Any]:
        status = job_worker.get_status()
        if status["state"] != "idle":
            raise HTTPException(status_code=409, detail="ابتدا پردازش فعلی را متوقف کنید.")
        seed = _seed_csv_path()
        if not seed:
            raise HTTPException(status_code=404, detail="فایل Liked_Songs.csv در مسیر سرور یافت نشد.")
        content = seed.read_bytes()
        tracks = parse_csv_bytes(content)
        cfg.csv_path.write_bytes(content)
        cfg.update_settings(csv_filename=seed.name)
        state_db.add_log("INFO", f"فایل {seed.name} بارگذاری شد ({len(tracks)} آهنگ).")
        return {"csv_filename": seed.name, "total_tracks": len(tracks)}

    @app.get("/api/csv/preview", dependencies=[Depends(require_auth)])
    def preview_csv(
        start_row: int | None = Query(default=None, ge=1),
        end_row: int | None = Query(default=None, ge=1),
        limit: int | None = Query(default=None, ge=1),
        search: str = Query(default=""),
        skip_sent: bool = Query(default=True),
        exclude_backup: bool = Query(default=True),
        exclude_keywords: bool = Query(default=True),
    ) -> dict[str, Any]:
        if not cfg.csv_path.exists():
            return {
                "csv_exists": False,
                "total_in_csv": 0,
                "matched_range_search": 0,
                "skipped_already_sent": 0,
                "skipped_in_backup": 0,
                "skipped_by_keywords": 0,
                "ready_to_send": 0,
                "sample": [],
            }
        tracks = parse_csv_file(cfg.csv_path)
        sent_uris = state_db.get_sent_uris() if skip_sent else set()
        preview = filter_tracks(
            tracks,
            start_row=start_row,
            end_row=end_row,
            limit=None,
            search=search,
            skip_uris=sent_uris,
        )
        pending = preview.to_process
        skipped_in_backup = 0
        if exclude_backup:
            backup_idx = _load_backup_index()
            if backup_idx is not None:
                filtered = [t for t in pending if not backup_idx.contains_item(t)]
                skipped_in_backup = len(pending) - len(filtered)
                pending = filtered

        skipped_by_keywords = 0
        if exclude_keywords:
            kws = cfg.get_settings().get_blocked_keywords_list()
            if kws:
                filtered_kw = [
                    t
                    for t in pending
                    if not find_blocked_keyword(f"{t.track_name} {t.album_name}", kws)
                ]
                skipped_by_keywords = len(pending) - len(filtered_kw)
                pending = filtered_kw

        if limit is not None and limit > 0:
            pending = pending[:limit]

        return {
            "csv_exists": True,
            "total_in_csv": preview.total_in_csv,
            "matched_range_search": preview.matched_range_search,
            "skipped_already_sent": preview.skipped_already_sent,
            "skipped_in_backup": skipped_in_backup,
            "skipped_by_keywords": skipped_by_keywords,
            "ready_to_send": len(pending),
            "sample": [
                {
                    "row_number": t.row_number,
                    "track_name": t.track_name,
                    "artist_names": t.artists_display,
                    "duration_seconds": t.duration_seconds,
                }
                for t in pending[:5]
            ],
        }

    @app.post("/api/upload-backup-csv", dependencies=[Depends(require_auth)])
    async def upload_backup_csv(file: UploadFile = File(...)) -> dict[str, Any]:
        content = await file.read()
        if not content:
            raise HTTPException(status_code=400, detail="فایل بکاپ خالی است.")
        try:
            idx = parse_backup_csv_bytes(content)
        except (ValueError, csv.Error) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        tmp_path = cfg.data_dir / "backup.csv.tmp"
        tmp_path.write_bytes(content)
        tmp_path.replace(cfg.backup_csv_path)
        app.state.last_artist_discovery = None

        filename = Path(file.filename or "backup.csv").name
        cfg.update_settings(backup_csv_filename=filename)
        state_db.add_log(
            "INFO",
            f"فایل دیتابیس بکاپ آپلود شد: {filename} ({idx.total_tracks} آهنگ، {idx.unique_artist_count} آرتیست)",
        )
        return {
            "backup_csv_filename": filename,
            "total_tracks": idx.total_tracks,
            "unique_artists": idx.unique_artist_count,
        }

    @app.delete("/api/backup-csv", dependencies=[Depends(require_auth)])
    def delete_backup_csv() -> dict[str, bool]:
        cfg.backup_csv_path.unlink(missing_ok=True)
        cfg.update_settings(backup_csv_filename="")
        app.state.last_artist_discovery = None
        state_db.add_log("WARNING", "فایل دیتابیس بکاپ حذف شد.")
        return {"backup_csv_exists": False}

    @app.get("/api/backup/artists", dependencies=[Depends(require_auth)])
    def list_backup_artists(
        q: str = Query(default=""),
        limit: int = Query(default=400, ge=1, le=3000),
    ) -> dict[str, Any]:
        idx = _load_backup_index()
        if idx is None:
            return {"backup_csv_exists": False, "total_artists": 0, "artists": []}
        all_artists = idx.list_artists()
        query = q.strip().lower()
        if query:
            filtered = [a for a in all_artists if query in a["name"].lower()]
        else:
            filtered = all_artists
        return {
            "backup_csv_exists": True,
            "total_artists": len(all_artists),
            "matched_artists": len(filtered),
            "artists": filtered[:limit],
        }

    def _evaluate_artist_tracks(
        tracks: list[TrackItem],
        *,
        exclude_backup: bool,
        skip_sent: bool,
        exclude_keywords: bool = True,
    ) -> tuple[list[TrackItem], int, int, int, list[dict[str, Any]]]:
        backup_idx = _load_backup_index() if exclude_backup else None
        sent_uris = state_db.get_sent_uris() if skip_sent else set()
        sent_idx = state_db.get_sent_backup_index() if skip_sent else None
        kws = cfg.get_settings().get_blocked_keywords_list() if exclude_keywords else []

        ready_tracks: list[TrackItem] = []
        skipped_in_backup = 0
        skipped_already_sent = 0
        skipped_by_keywords = 0
        items_preview: list[dict[str, Any]] = []

        for t in tracks:
            in_backup = backup_idx is not None and backup_idx.contains_item(t)
            already_sent = (
                (t.track_uri in sent_uris)
                or (sent_idx is not None and sent_idx.contains_item(t))
            )
            matched_kw = (
                find_blocked_keyword(f"{t.track_name} {t.album_name}", kws)
                if kws
                else None
            )
            if in_backup:
                skipped_in_backup += 1
                st = "in_backup"
            elif already_sent:
                skipped_already_sent += 1
                st = "already_sent"
            elif matched_kw:
                skipped_by_keywords += 1
                st = "blocked_keyword"
            else:
                ready_tracks.append(t)
                st = "ready"

            items_preview.append(
                {
                    "row_number": t.row_number,
                    "track_name": t.track_name,
                    "artist_names": t.artists_display,
                    "album_name": t.album_name,
                    "release_date": t.release_date,
                    "duration_seconds": t.duration_seconds,
                    "status": st,
                    "matched_keyword": matched_kw or "",
                }
            )
        return (
            ready_tracks,
            skipped_in_backup,
            skipped_already_sent,
            skipped_by_keywords,
            items_preview,
        )

    def _save_artist_queue(
        *,
        artists: list[str],
        recent_days: int | None,
        exclude_backup: bool,
        skip_sent: bool,
        tracks: list[TrackItem],
    ) -> None:
        payload = {
            "artists": artists,
            "recent_days": recent_days,
            "exclude_backup": exclude_backup,
            "skip_sent": skip_sent,
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
            "tracks": [t.to_dict() for t in tracks],
        }
        tmp = cfg.data_dir / "artist_queue.json.tmp"
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        tmp.replace(cfg.artist_queue_path)

    def _load_artist_queue() -> dict[str, Any] | None:
        if not cfg.artist_queue_path.exists():
            return None
        try:
            raw = json.loads(cfg.artist_queue_path.read_text(encoding="utf-8"))
            tracks = [TrackItem.from_dict(d) for d in (raw.get("tracks") or [])]
            return {
                "artists": list(raw.get("artists") or []),
                "recent_days": raw.get("recent_days"),
                "exclude_backup": bool(raw.get("exclude_backup", True)),
                "skip_sent": bool(raw.get("skip_sent", True)),
                "created_at": str(raw.get("created_at") or ""),
                "tracks": tracks,
            }
        except Exception:
            return None

    def _call_artist_fetcher(
        cleaned: list[str],
        *,
        recent_days: int | None,
        stop_event: threading.Event | None = None,
        on_progress: Callable[[int, int, str, int], None] | None = None,
    ) -> ArtistDiscoveryResult:
        if artist_fetcher_fn is fetch_artists_tracks:
            return artist_fetcher_fn(
                cleaned,
                recent_days=recent_days,
                cache_path=cfg.artist_id_cache_path,
                stop_event=stop_event,
                on_progress=on_progress,
            )
        return artist_fetcher_fn(cleaned, recent_days=recent_days)

    def _finalize_artist_discovery(
        cleaned: list[str],
        body: ArtistDiscoverRequest,
        disc: ArtistDiscoveryResult,
    ) -> tuple[dict[str, Any], list[TrackItem], int]:
        _save_artist_queue(
            artists=cleaned,
            recent_days=body.recent_days,
            exclude_backup=body.exclude_backup,
            skip_sent=body.skip_sent,
            tracks=disc.tracks,
        )

        (
            ready_tracks,
            skipped_in_backup,
            skipped_already_sent,
            skipped_by_keywords,
            items_preview,
        ) = _evaluate_artist_tracks(
            disc.tracks,
            exclude_backup=body.exclude_backup,
            skip_sent=body.skip_sent,
            exclude_keywords=body.exclude_keywords,
        )

        backup_mtime = cfg.backup_csv_path.stat().st_mtime if cfg.backup_csv_path.exists() else 0.0
        cache_key = (
            tuple(sorted(a.lower() for a in cleaned)),
            body.recent_days,
            body.exclude_backup,
            body.skip_sent,
            body.exclude_keywords,
            cfg.get_settings().blocked_keywords,
            backup_mtime,
        )
        skipped_total = skipped_in_backup + skipped_already_sent + skipped_by_keywords
        app.state.last_artist_discovery = {
            "key": cache_key,
            "ready_tracks": ready_tracks,
            "total_found": len(disc.tracks),
            "skipped_total": skipped_total,
        }

        payload = {
            "total_found": len(disc.tracks),
            "skipped_in_backup": skipped_in_backup,
            "skipped_already_sent": skipped_already_sent,
            "skipped_by_keywords": skipped_by_keywords,
            "ready_count": len(ready_tracks),
            "artist_errors": disc.artist_errors[:50],
            "artist_error_count": len(disc.artist_errors),
            "tracks": items_preview[:300],
        }
        return payload, ready_tracks, skipped_total

    def _run_artist_discovery(body: ArtistDiscoverRequest) -> dict[str, Any]:
        cleaned = [a.strip() for a in body.artists if a and a.strip()]
        if not cleaned:
            raise HTTPException(status_code=400, detail="حداقل یک نام آرتیست وارد یا انتخاب کنید.")

        try:
            disc = _call_artist_fetcher(cleaned, recent_days=body.recent_days)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"خطا در دریافت لیست آهنگ‌ها: {exc}") from exc

        payload, _, _ = _finalize_artist_discovery(cleaned, body, disc)
        return payload

    @app.post("/api/artists/discover", dependencies=[Depends(require_auth)])
    def discover_artists(body: ArtistDiscoverRequest) -> dict[str, Any]:
        return _run_artist_discovery(body)

    @app.post("/api/artists/discover/start", dependencies=[Depends(require_auth)])
    def start_async_artist_discovery(body: ArtistAsyncDiscoverRequest) -> dict[str, Any]:
        nonlocal disc_thread
        cleaned = [a.strip() for a in body.artists if a and a.strip()]
        if not cleaned:
            raise HTTPException(status_code=400, detail="حداقل یک نام آرتیست وارد یا انتخاب کنید.")

        with disc_lock:
            if disc_thread and disc_thread.is_alive():
                raise HTTPException(status_code=409, detail="اسکن آرتیست‌ها در حال اجراست.")
            disc_stop_event.clear()
            disc_state.update(
                {
                    "state": "running",
                    "total_artists": len(cleaned),
                    "done_artists": 0,
                    "current_artist": "",
                    "raw_found": 0,
                    "percent": 0.0,
                    "error": "",
                    "auto_started": False,
                    "result": None,
                }
            )

            def _worker() -> None:
                def on_prog(done: int, total: int, cur_artist: str, raw_cnt: int) -> None:
                    with disc_lock:
                        disc_state["done_artists"] = done
                        disc_state["total_artists"] = total
                        disc_state["current_artist"] = cur_artist
                        disc_state["raw_found"] = raw_cnt
                        disc_state["percent"] = round((done / total) * 100, 1) if total else 0.0

                try:
                    disc = _call_artist_fetcher(
                        cleaned,
                        recent_days=body.recent_days,
                        stop_event=disc_stop_event,
                        on_progress=on_prog,
                    )
                    payload, ready_tracks, skipped_total = _finalize_artist_discovery(
                        cleaned, body, disc
                    )
                    auto_started = False
                    if body.auto_start and ready_tracks and not disc_stop_event.is_set():
                        try:
                            job_worker.start(
                                JobFilterOptions(
                                    limit=body.limit,
                                    skip_sent=body.skip_sent,
                                    exclude_backup=body.exclude_backup,
                                    exclude_keywords=body.exclude_keywords,
                                    mode="artist",
                                ),
                                custom_tracks=ready_tracks,
                                custom_matched=len(disc.tracks),
                                custom_skipped=skipped_total,
                            )
                            auto_started = True
                        except Exception as exc:
                            state_db.add_log("ERROR", f"خطا در شروع خودکار دانلود آرتیست‌ها: {exc}")

                    with disc_lock:
                        disc_state["state"] = "done"
                        disc_state["percent"] = 100.0 if not disc_stop_event.is_set() else disc_state["percent"]
                        disc_state["result"] = payload
                        disc_state["auto_started"] = auto_started
                    state_db.add_log(
                        "INFO",
                        f"اسکن {len(cleaned)} آرتیست پایان یافت: {payload['total_found']} آهنگ کل | {payload['ready_count']} آماده دانلود.",
                    )
                except Exception as exc:
                    with disc_lock:
                        disc_state["state"] = "error"
                        disc_state["error"] = str(exc)
                    state_db.add_log("ERROR", f"خطا در اسکن آرتیست‌ها: {exc}")

            disc_thread = threading.Thread(target=_worker, daemon=True, name="artist-discover")
            disc_thread.start()
            return dict(disc_state)

    @app.get("/api/artists/discover/status", dependencies=[Depends(require_auth)])
    def get_async_artist_discovery_status() -> dict[str, Any]:
        with disc_lock:
            return dict(disc_state)

    @app.post("/api/artists/discover/stop", dependencies=[Depends(require_auth)])
    def stop_async_artist_discovery() -> dict[str, Any]:
        with disc_lock:
            if disc_state["state"] == "running":
                disc_stop_event.set()
                disc_state["state"] = "stopping"
            return dict(disc_state)

    @app.get("/api/artists/queue", dependencies=[Depends(require_auth)])
    def get_saved_artist_queue() -> dict[str, Any]:
        saved = _load_artist_queue()
        if not saved:
            return {"exists": False}
        (
            ready_tracks,
            skipped_in_backup,
            skipped_already_sent,
            skipped_by_keywords,
            items_preview,
        ) = _evaluate_artist_tracks(
            saved["tracks"],
            exclude_backup=saved["exclude_backup"],
            skip_sent=saved["skip_sent"],
            exclude_keywords=True,
        )
        return {
            "exists": True,
            "artists": saved["artists"],
            "recent_days": saved["recent_days"],
            "exclude_backup": saved["exclude_backup"],
            "skip_sent": saved["skip_sent"],
            "created_at": saved["created_at"],
            "total_found": len(saved["tracks"]),
            "skipped_in_backup": skipped_in_backup,
            "skipped_already_sent": skipped_already_sent,
            "skipped_by_keywords": skipped_by_keywords,
            "ready_count": len(ready_tracks),
            "tracks": items_preview[:300],
        }

    @app.post("/api/artists/queue/resume", dependencies=[Depends(require_auth)])
    def resume_saved_artist_queue(body: RetryFailedRequest | None = None) -> dict[str, Any]:
        saved = _load_artist_queue()
        if not saved:
            raise HTTPException(status_code=404, detail="صف ذخیره‌شده‌ای برای آرتیست‌ها وجود ندارد.")
        (
            ready_tracks,
            skipped_in_backup,
            skipped_already_sent,
            skipped_by_keywords,
            _,
        ) = _evaluate_artist_tracks(
            saved["tracks"],
            exclude_backup=saved["exclude_backup"],
            skip_sent=saved["skip_sent"],
            exclude_keywords=True,
        )
        if not ready_tracks:
            raise HTTPException(
                status_code=400,
                detail="تمام آهنگ‌های این صف قبلاً ارسال شده‌اند یا فیلتر شده‌اند.",
            )
        try:
            return job_worker.start(
                JobFilterOptions(
                    limit=body.limit if body else None,
                    skip_sent=saved["skip_sent"],
                    exclude_backup=saved["exclude_backup"],
                    exclude_keywords=True,
                    mode="artist",
                ),
                custom_tracks=ready_tracks,
                custom_matched=len(saved["tracks"]),
                custom_skipped=skipped_in_backup + skipped_already_sent + skipped_by_keywords,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.delete("/api/artists/queue", dependencies=[Depends(require_auth)])
    def delete_saved_artist_queue() -> dict[str, bool]:
        cfg.artist_queue_path.unlink(missing_ok=True)
        return {"exists": False}

    @app.post("/api/artists/start", dependencies=[Depends(require_auth)])
    def start_artists_job(body: ArtistStartRequest) -> dict[str, Any]:
        cleaned = [a.strip() for a in body.artists if a and a.strip()]
        if not cleaned:
            raise HTTPException(status_code=400, detail="حداقل یک نام آرتیست وارد یا انتخاب کنید.")

        backup_mtime = cfg.backup_csv_path.stat().st_mtime if cfg.backup_csv_path.exists() else 0.0
        cache_key = (
            tuple(sorted(a.lower() for a in cleaned)),
            body.recent_days,
            body.exclude_backup,
            body.skip_sent,
            body.exclude_keywords,
            cfg.get_settings().blocked_keywords,
            backup_mtime,
        )
        cached = app.state.last_artist_discovery
        if cached and cached.get("key") == cache_key:
            ready_tracks = cached["ready_tracks"]
            total_found = cached["total_found"]
            skipped_total = cached["skipped_total"]
        else:
            res = _run_artist_discovery(body)
            cached = app.state.last_artist_discovery
            ready_tracks = cached["ready_tracks"] if cached else []
            total_found = res["total_found"]
            skipped_total = (
                res["skipped_in_backup"]
                + res["skipped_already_sent"]
                + res.get("skipped_by_keywords", 0)
            )

        if not ready_tracks:
            raise HTTPException(
                status_code=400,
                detail="هیچ آهنگ جدیدی (خارج از دیتابیس بکاپ و ارسال‌شده‌ها) پیدا نشد.",
            )

        try:
            return job_worker.start(
                JobFilterOptions(
                    limit=body.limit,
                    skip_sent=body.skip_sent,
                    exclude_backup=body.exclude_backup,
                    exclude_keywords=body.exclude_keywords,
                    mode="artist",
                ),
                custom_tracks=ready_tracks,
                custom_matched=total_found,
                custom_skipped=skipped_total,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/upload-cookies", dependencies=[Depends(require_auth)])
    async def upload_cookies(
        file: UploadFile = File(...),
        slot: int = Query(default=1, ge=1, le=3),
    ) -> dict[str, Any]:
        content = await file.read()
        text = content.decode("utf-8", errors="replace").strip()
        if not text:
            raise HTTPException(status_code=400, detail="فایل cookies.txt خالی است.")
        # Basic sanity check: Netscape cookie lines have tab-separated columns or comment header
        lines = [ln for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("#")]
        if not lines or not any("\t" in ln for ln in lines):
            raise HTTPException(
                status_code=400,
                detail="فرمت فایل کوکی معتبر نیست. لطفاً خروجی فرمت Netscape (cookies.txt) آپلود کنید.",
            )
        target_path = cfg.get_cookie_slot_path(slot)
        tmp_cookies = cfg.data_dir / f"cookies_{slot}.txt.tmp"
        tmp_cookies.write_text(text + "\n", encoding="utf-8")
        tmp_cookies.replace(target_path)
        cfg.update_settings(cookies_enabled=True)
        state_db.add_log("INFO", f"فایل کوکی اسلات {slot} آپلود و فعال شد ({len(lines)} ردیف کوکی).")
        job_worker.notify_settings_changed(reset_expired_cookies=True)
        slots = cfg.get_cookie_slots_status()
        return {
            "slot": slot,
            "cookies_exists": any(slots),
            "cookie_slots": slots,
            "cookies_enabled": True,
            "cookie_lines": len(lines),
        }

    @app.delete("/api/cookies", dependencies=[Depends(require_auth)])
    def delete_cookies(slot: int | None = Query(default=None, ge=1, le=3)) -> dict[str, Any]:
        if slot is None:
            for p in cfg.cookie_slot_paths:
                p.unlink(missing_ok=True)
            state_db.add_log("WARNING", "همه فایل‌های cookies.txt حذف شدند.")
        else:
            cfg.get_cookie_slot_path(slot).unlink(missing_ok=True)
            state_db.add_log("WARNING", f"فایل کوکی اسلات {slot} حذف شد.")
        job_worker.notify_settings_changed(reset_expired_cookies=True)
        slots = cfg.get_cookie_slots_status()
        return {"cookies_exists": any(slots), "cookie_slots": slots}

    @app.get("/api/status", dependencies=[Depends(require_auth)])
    def get_status() -> dict[str, Any]:
        return {
            "job": job_worker.get_status(),
            "db_summary": state_db.get_summary_counts(),
            "logs": state_db.get_logs(limit=150),
            "failed_tracks": state_db.get_failed_tracks(limit=200),
        }

    @app.post("/api/job/start", dependencies=[Depends(require_auth)])
    def start_job(body: StartJobRequest) -> dict[str, Any]:
        if body.start_row and body.end_row and body.start_row > body.end_row:
            raise HTTPException(
                status_code=400, detail="شماره ردیف شروع نمی‌تواند بزرگ‌تر از ردیف پایان باشد."
            )
        try:
            return job_worker.start(
                JobFilterOptions(
                    start_row=body.start_row,
                    end_row=body.end_row,
                    limit=body.limit,
                    search=body.search,
                    skip_sent=body.skip_sent,
                    exclude_backup=body.exclude_backup,
                    exclude_keywords=body.exclude_keywords,
                    mode="csv",
                )
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/job/retry-failed", dependencies=[Depends(require_auth)])
    def retry_failed(body: RetryFailedRequest | None = None) -> dict[str, Any]:
        try:
            return job_worker.start(
                JobFilterOptions(
                    limit=body.limit if body else None,
                    mode="retry_failed",
                )
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/job/pause", dependencies=[Depends(require_auth)])
    def pause_job() -> dict[str, Any]:
        return job_worker.pause()

    @app.post("/api/job/resume", dependencies=[Depends(require_auth)])
    def resume_job() -> dict[str, Any]:
        return job_worker.resume()

    @app.post("/api/job/stop", dependencies=[Depends(require_auth)])
    def stop_job() -> dict[str, Any]:
        return job_worker.stop()

    @app.get("/api/failed/download", dependencies=[Depends(require_auth)])
    def download_failed_csv() -> Response:
        data = state_db.export_failed_csv()
        return Response(
            content=data,
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="failed_songs.csv"'},
        )

    @app.post("/api/logs/clear", dependencies=[Depends(require_auth)])
    def clear_logs() -> dict[str, bool]:
        state_db.clear_logs()
        return {"ok": True}

    @app.post("/api/state/reset-failed", dependencies=[Depends(require_auth)])
    def reset_failed() -> dict[str, int]:
        if job_worker.get_status()["state"] != "idle":
            raise HTTPException(status_code=409, detail="ابتدا پردازش را متوقف کنید.")
        removed = state_db.reset_failed()
        state_db.add_log("INFO", f"لیست خطاها پاک شد ({removed} مورد).")
        return {"removed": removed}

    @app.post("/api/state/reset-all", dependencies=[Depends(require_auth)])
    def reset_all() -> dict[str, bool]:
        if job_worker.get_status()["state"] != "idle":
            raise HTTPException(status_code=409, detail="ابتدا پردازش را متوقف کنید.")
        state_db.reset_all()
        state_db.add_log("WARNING", "تاریخچه کل آهنگ‌های ارسال‌شده و خطاها ریست شد.")
        return {"ok": True}

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(_req: Request, exc: Exception) -> JSONResponse:
        return JSONResponse(status_code=500, content={"detail": f"Internal error: {exc}"})

    return app


app = create_app()
