"""FastAPI server and REST API for the Spotify-to-Telegram Web GUI."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import time
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, Response, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
import httpx
from pydantic import BaseModel, Field

from app.config import ConfigManager
from app.csv_parser import filter_tracks, parse_csv_bytes, parse_csv_file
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
    main_channel_id: str | None = None
    large_channel_id: str | None = None
    audio_bitrate: str | None = None
    delay_seconds: float | None = Field(default=None, ge=0.5, le=60.0)
    size_threshold_mb: float | None = Field(default=None, ge=1.0, le=48.0)
    download_workers: int | None = Field(default=None, ge=1, le=6)
    cookies_enabled: bool | None = None


class TelegramTestRequest(BaseModel):
    telegram_bot_token: str | None = None
    main_channel_id: str | None = None
    large_channel_id: str | None = None


class StartJobRequest(BaseModel):
    start_row: int | None = Field(default=None, ge=1)
    end_row: int | None = Field(default=None, ge=1)
    limit: int | None = Field(default=None, ge=1)
    search: str = ""
    skip_sent: bool = True


class RetryFailedRequest(BaseModel):
    limit: int | None = Field(default=None, ge=1)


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
) -> FastAPI:
    cfg = config_manager or ConfigManager()
    state_db = db or StateDB(cfg.db_path)
    job_worker = worker or JobWorker(cfg, state_db)
    session_secret = cfg.get_session_secret()

    app = FastAPI(title="Spotify to Telegram Downloader", version="1.0.0")
    app.state.config = cfg
    app.state.db = state_db
    app.state.worker = job_worker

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
        data = settings.to_public_dict(
            cookies_exists=cfg.cookies_path.exists(),
            csv_exists=cfg.csv_path.exists(),
        )
        data["csv_total_tracks"] = _csv_count()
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
            main_channel_id=body.main_channel_id,
            large_channel_id=body.large_channel_id,
            audio_bitrate=body.audio_bitrate,
            delay_seconds=body.delay_seconds,
            size_threshold_mb=body.size_threshold_mb,
            download_workers=body.download_workers,
            cookies_enabled=body.cookies_enabled,
        )
        state_db.add_log("INFO", "تنظیمات ذخیره شد.")
        data = updated.to_public_dict(
            cookies_exists=cfg.cookies_path.exists(),
            csv_exists=cfg.csv_path.exists(),
        )
        data["csv_total_tracks"] = _csv_count()
        return data

    @app.post("/api/test-telegram", dependencies=[Depends(require_auth)])
    def test_telegram(body: TelegramTestRequest) -> dict[str, Any]:
        settings = cfg.get_settings()
        token = (body.telegram_bot_token or "").strip() or settings.telegram_bot_token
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
        try:
            res = test_telegram_setup(
                bot_token=token,
                main_channel_id=main_id,
                large_channel_id=large_id,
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
        except ValueError as exc:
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
    ) -> dict[str, Any]:
        if not cfg.csv_path.exists():
            return {
                "csv_exists": False,
                "total_in_csv": 0,
                "matched_range_search": 0,
                "skipped_already_sent": 0,
                "ready_to_send": 0,
                "sample": [],
            }
        tracks = parse_csv_file(cfg.csv_path)
        sent_uris = state_db.get_sent_uris() if skip_sent else set()
        preview = filter_tracks(
            tracks,
            start_row=start_row,
            end_row=end_row,
            limit=limit,
            search=search,
            skip_uris=sent_uris,
        )
        return {
            "csv_exists": True,
            "total_in_csv": preview.total_in_csv,
            "matched_range_search": preview.matched_range_search,
            "skipped_already_sent": preview.skipped_already_sent,
            "ready_to_send": len(preview.to_process),
            "sample": [
                {
                    "row_number": t.row_number,
                    "track_name": t.track_name,
                    "artist_names": t.artists_display,
                    "duration_seconds": t.duration_seconds,
                }
                for t in preview.to_process[:5]
            ],
        }

    @app.post("/api/upload-cookies", dependencies=[Depends(require_auth)])
    async def upload_cookies(file: UploadFile = File(...)) -> dict[str, Any]:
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
        cfg.cookies_path.write_text(text + "\n", encoding="utf-8")
        cfg.update_settings(cookies_enabled=True)
        state_db.add_log("INFO", f"فایل cookies.txt آپلود و فعال شد ({len(lines)} ردیف کوکی).")
        return {"cookies_exists": True, "cookies_enabled": True, "cookie_lines": len(lines)}

    @app.delete("/api/cookies", dependencies=[Depends(require_auth)])
    def delete_cookies() -> dict[str, Any]:
        cfg.cookies_path.unlink(missing_ok=True)
        state_db.add_log("WARNING", "فایل cookies.txt حذف شد.")
        return {"cookies_exists": False}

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
