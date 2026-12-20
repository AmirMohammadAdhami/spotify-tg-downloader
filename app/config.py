"""Configuration and persistent settings management."""

from __future__ import annotations

import json
import os
import secrets
import tempfile
import threading
from dataclasses import asdict, dataclass
from pathlib import Path

from app.csv_parser import parse_blocked_keywords


DEFAULT_DATA_DIR = Path(os.environ.get("DATA_DIR", "./data")).resolve()
DEFAULT_TEMP_DIR = Path(
    os.environ.get("TEMP_DIR", str(Path(tempfile.gettempdir()) / "spotify_tg_dl"))
).resolve()


def _mask_token(token: str) -> str:
    t = token.strip()
    if len(t) > 10:
        return f"{t[:6]}...{t[-4:]}"
    return "***" if t else ""


DEFAULT_BLOCKED_KEYWORDS = "mix, mixed, remix, remixed, remixes, megamix, mashup, medley"


@dataclass
class AppSettings:
    """User-editable settings persisted in data/config.json."""

    telegram_bot_token: str = ""
    telegram_bot_token_2: str = ""
    telegram_bot_token_3: str = ""
    main_channel_id: str = ""
    large_channel_id: str = ""
    admin_chat_id: str = ""
    audio_bitrate: str = "m4a"
    delay_seconds: float = 3.5
    size_threshold_mb: float = 20.0
    download_workers: int = 3
    cookies_enabled: bool = True
    blocked_keywords: str = DEFAULT_BLOCKED_KEYWORDS
    csv_filename: str = ""
    backup_csv_filename: str = ""

    def get_blocked_keywords_list(self) -> list[str]:
        return parse_blocked_keywords(self.blocked_keywords)

    def get_bot_tokens(self) -> list[str]:
        """Return deduplicated list of configured non-empty bot tokens (up to 3)."""
        tokens: list[str] = []
        for raw in (self.telegram_bot_token, self.telegram_bot_token_2, self.telegram_bot_token_3):
            tok = raw.strip()
            if tok and tok not in tokens:
                tokens.append(tok)
        return tokens

    def to_public_dict(
        self,
        cookies_exists: bool,
        csv_exists: bool,
        backup_csv_exists: bool = False,
        cookie_slots: list[bool] | None = None,
    ) -> dict:
        """Return settings safe to expose to the frontend UI."""
        tok1 = self.telegram_bot_token.strip()
        tok2 = self.telegram_bot_token_2.strip()
        tok3 = self.telegram_bot_token_3.strip()
        slots = cookie_slots if cookie_slots is not None else [cookies_exists, False, False]

        return {
            "has_bot_token": bool(tok1),
            "bot_token_masked": _mask_token(tok1),
            "has_bot_token_2": bool(tok2),
            "bot_token_2_masked": _mask_token(tok2),
            "has_bot_token_3": bool(tok3),
            "bot_token_3_masked": _mask_token(tok3),
            "bot_count": len(self.get_bot_tokens()),
            "main_channel_id": self.main_channel_id,
            "large_channel_id": self.large_channel_id,
            "admin_chat_id": self.admin_chat_id,
            "audio_bitrate": self.audio_bitrate,
            "delay_seconds": self.delay_seconds,
            "size_threshold_mb": self.size_threshold_mb,
            "download_workers": self.download_workers,
            "cookies_enabled": self.cookies_enabled,
            "cookies_exists": any(slots),
            "cookie_slots": slots,
            "blocked_keywords": self.blocked_keywords,
            "csv_filename": self.csv_filename,
            "csv_exists": csv_exists,
            "backup_csv_filename": self.backup_csv_filename,
            "backup_csv_exists": backup_csv_exists,
        }


class ConfigManager:
    """Thread-safe configuration loader/saver backed by JSON and env defaults."""

    VALID_BITRATES = {"m4a", "128", "192", "320"}

    def __init__(self, data_dir: Path | None = None, temp_dir: Path | None = None) -> None:
        self.data_dir = (data_dir or DEFAULT_DATA_DIR).resolve()
        self.temp_dir = (temp_dir or DEFAULT_TEMP_DIR).resolve()
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.temp_dir.mkdir(parents=True, exist_ok=True)

        self.config_path = self.data_dir / "config.json"
        self.db_path = self.data_dir / "state.db"
        self.csv_path = self.data_dir / "current.csv"
        self.backup_csv_path = self.data_dir / "backup.csv"
        self.artist_queue_path = self.data_dir / "artist_queue.json"
        self.artist_id_cache_path = self.data_dir / "artist_id_cache.json"
        self.cookies_path = self.data_dir / "cookies.txt"
        self.cookie_slot_paths = [
            self.cookies_path,
            self.data_dir / "cookies_2.txt",
            self.data_dir / "cookies_3.txt",
        ]
        self.secret_path = self.data_dir / ".session_secret"

        self._lock = threading.Lock()
        self._settings = self._load()

    def _env_defaults(self) -> AppSettings:
        bitrate = os.environ.get("AUDIO_BITRATE", "m4a").strip().lower()
        if bitrate not in self.VALID_BITRATES:
            bitrate = "m4a"
        try:
            delay = float(os.environ.get("DELAY_SECONDS", "3.5"))
        except ValueError:
            delay = 3.5
        try:
            threshold = float(os.environ.get("SIZE_THRESHOLD_MB", "20.0"))
        except ValueError:
            threshold = 20.0
        try:
            workers = int(os.environ.get("DOWNLOAD_WORKERS", "3"))
        except ValueError:
            workers = 3

        return AppSettings(
            telegram_bot_token=os.environ.get("TELEGRAM_BOT_TOKEN", "").strip(),
            telegram_bot_token_2=os.environ.get("TELEGRAM_BOT_TOKEN_2", "").strip(),
            telegram_bot_token_3=os.environ.get("TELEGRAM_BOT_TOKEN_3", "").strip(),
            main_channel_id=os.environ.get("MAIN_CHANNEL_ID", "").strip(),
            large_channel_id=os.environ.get("LARGE_CHANNEL_ID", "").strip(),
            admin_chat_id=os.environ.get("ADMIN_CHAT_ID", "").strip(),
            audio_bitrate=bitrate,
            delay_seconds=max(0.5, min(60.0, delay)),
            size_threshold_mb=max(1.0, min(48.0, threshold)),
            download_workers=max(1, min(6, workers)),
            cookies_enabled=True,
            blocked_keywords=os.environ.get("BLOCKED_KEYWORDS", DEFAULT_BLOCKED_KEYWORDS).strip(),
            csv_filename="",
            backup_csv_filename="",
        )

    def _load(self) -> AppSettings:
        defaults = self._env_defaults()
        if not self.config_path.exists():
            return defaults
        try:
            raw = json.loads(self.config_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return defaults

        bitrate = str(raw.get("audio_bitrate", defaults.audio_bitrate)).strip()
        if bitrate not in self.VALID_BITRATES:
            bitrate = defaults.audio_bitrate

        try:
            delay = float(raw.get("delay_seconds", defaults.delay_seconds))
        except (TypeError, ValueError):
            delay = defaults.delay_seconds

        try:
            threshold = float(raw.get("size_threshold_mb", defaults.size_threshold_mb))
        except (TypeError, ValueError):
            threshold = defaults.size_threshold_mb

        try:
            workers = int(raw.get("download_workers", defaults.download_workers))
        except (TypeError, ValueError):
            workers = defaults.download_workers

        return AppSettings(
            telegram_bot_token=str(
                raw.get("telegram_bot_token") or defaults.telegram_bot_token
            ).strip(),
            telegram_bot_token_2=str(
                raw.get("telegram_bot_token_2") or defaults.telegram_bot_token_2
            ).strip(),
            telegram_bot_token_3=str(
                raw.get("telegram_bot_token_3") or defaults.telegram_bot_token_3
            ).strip(),
            main_channel_id=str(
                raw.get("main_channel_id") if raw.get("main_channel_id") is not None else defaults.main_channel_id
            ).strip(),
            large_channel_id=str(
                raw.get("large_channel_id") if raw.get("large_channel_id") is not None else defaults.large_channel_id
            ).strip(),
            admin_chat_id=str(
                raw.get("admin_chat_id") if raw.get("admin_chat_id") is not None else defaults.admin_chat_id
            ).strip(),
            audio_bitrate=bitrate,
            delay_seconds=max(0.5, min(60.0, delay)),
            size_threshold_mb=max(1.0, min(48.0, threshold)),
            download_workers=max(1, min(6, workers)),
            cookies_enabled=bool(raw.get("cookies_enabled", defaults.cookies_enabled)),
            blocked_keywords=str(
                raw.get("blocked_keywords") if raw.get("blocked_keywords") is not None else defaults.blocked_keywords
            ).strip(),
            csv_filename=str(raw.get("csv_filename", "")).strip(),
            backup_csv_filename=str(raw.get("backup_csv_filename", "")).strip(),
        )

    def get_settings(self) -> AppSettings:
        with self._lock:
            return AppSettings(**asdict(self._settings))

    def update_settings(self, **updates: object) -> AppSettings:
        with self._lock:
            current = asdict(self._settings)
            if "telegram_bot_token" in updates:
                token = str(updates["telegram_bot_token"] or "").strip()
                if token:
                    current["telegram_bot_token"] = token
            if updates.get("clear_bot_token"):
                current["telegram_bot_token"] = ""
            if "telegram_bot_token_2" in updates:
                token2 = str(updates["telegram_bot_token_2"] or "").strip()
                if token2:
                    current["telegram_bot_token_2"] = token2
            if updates.get("clear_bot_token_2"):
                current["telegram_bot_token_2"] = ""
            if "telegram_bot_token_3" in updates:
                token3 = str(updates["telegram_bot_token_3"] or "").strip()
                if token3:
                    current["telegram_bot_token_3"] = token3
            if updates.get("clear_bot_token_3"):
                current["telegram_bot_token_3"] = ""
            if "main_channel_id" in updates and updates["main_channel_id"] is not None:
                current["main_channel_id"] = str(updates["main_channel_id"]).strip()
            if "large_channel_id" in updates and updates["large_channel_id"] is not None:
                current["large_channel_id"] = str(updates["large_channel_id"]).strip()
            if "admin_chat_id" in updates and updates["admin_chat_id"] is not None:
                current["admin_chat_id"] = str(updates["admin_chat_id"]).strip()
            if "audio_bitrate" in updates and updates["audio_bitrate"] is not None:
                br = str(updates["audio_bitrate"]).strip()
                if br in self.VALID_BITRATES:
                    current["audio_bitrate"] = br
            if "delay_seconds" in updates and updates["delay_seconds"] is not None:
                try:
                    current["delay_seconds"] = max(0.5, min(60.0, float(updates["delay_seconds"])))
                except (TypeError, ValueError):
                    pass
            if "size_threshold_mb" in updates and updates["size_threshold_mb"] is not None:
                try:
                    current["size_threshold_mb"] = max(
                        1.0, min(48.0, float(updates["size_threshold_mb"]))
                    )
                except (TypeError, ValueError):
                    pass
            if "download_workers" in updates and updates["download_workers"] is not None:
                try:
                    current["download_workers"] = max(1, min(6, int(updates["download_workers"])))
                except (TypeError, ValueError):
                    pass
            if "cookies_enabled" in updates and updates["cookies_enabled"] is not None:
                current["cookies_enabled"] = bool(updates["cookies_enabled"])
            if "blocked_keywords" in updates and updates["blocked_keywords"] is not None:
                current["blocked_keywords"] = str(updates["blocked_keywords"]).strip()
            if "csv_filename" in updates and updates["csv_filename"] is not None:
                current["csv_filename"] = str(updates["csv_filename"]).strip()
            if "backup_csv_filename" in updates and updates["backup_csv_filename"] is not None:
                current["backup_csv_filename"] = str(updates["backup_csv_filename"]).strip()

            self._settings = AppSettings(**current)
            self.config_path.write_text(
                json.dumps(current, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            return AppSettings(**current)

    def get_admin_password(self) -> str:
        return os.environ.get("ADMIN_PASSWORD", "changeme").strip()

    def is_default_password(self) -> bool:
        return self.get_admin_password() == "changeme"

    def get_session_secret(self) -> str:
        env_secret = os.environ.get("SESSION_SECRET", "").strip()
        if env_secret:
            return env_secret
        if self.secret_path.exists():
            saved = self.secret_path.read_text(encoding="utf-8").strip()
            if saved:
                return saved
        generated = secrets.token_hex(32)
        self.secret_path.write_text(generated, encoding="utf-8")
        return generated

    def get_cookie_slot_path(self, slot: int) -> Path:
        idx = max(1, min(3, slot)) - 1
        return self.cookie_slot_paths[idx]

    def get_cookie_slots_status(self) -> list[bool]:
        return [p.exists() for p in self.cookie_slot_paths]

    def active_cookies_paths(self) -> list[Path]:
        settings = self.get_settings()
        if not settings.cookies_enabled:
            return []
        return [p for p in self.cookie_slot_paths if p.exists()]

    def active_cookies_path(self) -> Path | None:
        paths = self.active_cookies_paths()
        return paths[0] if paths else None
