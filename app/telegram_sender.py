"""Telegram Bot API audio uploader with channel routing and FloodWait handling."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from app.csv_parser import TrackItem
from app.downloader import DownloadedAudio


class TelegramConfigError(Exception):
    """Fatal bot/channel configuration error (e.g. invalid token or bot not channel admin)."""


class TelegramSendError(Exception):
    """Track-level upload error after retries."""


class TelegramFloodWaitError(TelegramSendError):
    """Raised on 429 when caller handles multi-bot failover."""

    def __init__(self, retry_after: float, message: str) -> None:
        super().__init__(message)
        self.retry_after = retry_after


@dataclass
class SendResult:
    """Result of uploading one audio file to Telegram."""

    target_channel: str  # "main" or "large"
    chat_id: str
    message_id: int | None
    file_size_bytes: int


def _sleep_interruptible(seconds: float, stop_event: threading.Event | None) -> bool:
    """Sleep in short slices so Stop requests interrupt immediately. Returns False if stopped."""
    deadline = time.monotonic() + max(0.0, seconds)
    while time.monotonic() < deadline:
        if stop_event and stop_event.is_set():
            return False
        remaining = deadline - time.monotonic()
        time.sleep(min(0.25, max(0.0, remaining)))
    return not (stop_event and stop_event.is_set())


def _is_config_error(status_code: int, description: str) -> bool:
    desc = description.lower()
    if status_code == 401:
        return True
    config_phrases = (
        "unauthorized",
        "chat not found",
        "not enough rights",
        "need administrator rights",
        "bot is not a member",
        "bot was kicked",
        "have no rights to send",
        "chat_write_forbidden",
    )
    return any(p in desc for p in config_phrases)


def _safe_filename(item: TrackItem, ext: str = ".mp3") -> str:
    raw = f"{item.artists_display} - {item.track_name}".strip()
    cleaned = "".join(ch if ch not in '\\/:*?"<>|' else "_" for ch in raw)
    cleaned = " ".join(cleaned.split())
    ext_clean = ext if ext.startswith(".") else f".{ext}"
    return (cleaned[:120] or f"track_{item.row_number}") + ext_clean


def send_audio_to_telegram(
    *,
    bot_token: str,
    main_channel_id: str,
    large_channel_id: str,
    size_threshold_mb: float,
    item: TrackItem,
    audio: DownloadedAudio,
    stop_event: threading.Event | None = None,
    raise_on_floodwait: bool = False,
) -> SendResult:
    """Route audio by size (<= threshold -> main, > threshold -> large) and upload without caption."""
    token = bot_token.strip()
    if not token:
        raise TelegramConfigError("Telegram Bot Token is not configured.")
    if not main_channel_id.strip():
        raise TelegramConfigError("Main Channel ID is not configured.")

    threshold_bytes = int(size_threshold_mb * 1024 * 1024)
    is_large = audio.file_size_bytes > threshold_bytes

    if is_large:
        chat_id = large_channel_id.strip()
        if not chat_id:
            mb = audio.file_size_bytes / (1024 * 1024)
            raise TelegramSendError(
                f"File is {mb:.1f} MB (>{size_threshold_mb:.0f} MB) and Large Channel ID is not configured."
            )
        target_label = "large"
    else:
        chat_id = main_channel_id.strip()
        target_label = "main"

    url = f"https://api.telegram.org/bot{token}/sendAudio"
    file_ext = getattr(audio, "file_ext", ".mp3") or ".mp3"
    mime_type = getattr(audio, "mime_type", "audio/mpeg") or "audio/mpeg"
    upload_name = _safe_filename(item, ext=file_ext)

    timeout = httpx.Timeout(connect=15.0, write=180.0, read=180.0, pool=15.0)
    max_attempts = 5

    for attempt in range(1, max_attempts + 1):
        if stop_event and stop_event.is_set():
            raise TelegramSendError("Stopped by user.")

        data: dict[str, Any] = {
            "chat_id": chat_id,
            "title": item.track_name[:256],
            "performer": item.artists_display[:256],
            "duration": str(audio.duration_seconds),
        }

        try:
            with httpx.Client(timeout=timeout) as client:
                with audio.mp3_path.open("rb") as af:
                    files: dict[str, Any] = {
                        "audio": (upload_name, af, mime_type),
                    }
                    thumb_handle = None
                    try:
                        if audio.thumbnail_path and audio.thumbnail_path.exists():
                            thumb_handle = audio.thumbnail_path.open("rb")
                            files["thumbnail"] = ("thumb.jpg", thumb_handle, "image/jpeg")
                        resp = client.post(url, data=data, files=files)
                    finally:
                        if thumb_handle is not None:
                            thumb_handle.close()
        except httpx.HTTPError as exc:
            if attempt >= max_attempts:
                raise TelegramSendError(f"Network error sending audio: {exc}") from exc
            if not _sleep_interruptible(min(30, 3 * attempt), stop_event):
                raise TelegramSendError("Stopped by user.")
            continue

        try:
            payload = resp.json()
        except ValueError:
            payload = {"ok": False, "description": resp.text[:300]}

        if resp.status_code == 200 and payload.get("ok"):
            msg_id = (payload.get("result") or {}).get("message_id")
            return SendResult(
                target_channel=target_label,
                chat_id=chat_id,
                message_id=msg_id,
                file_size_bytes=audio.file_size_bytes,
            )

        error_code = int(payload.get("error_code") or resp.status_code)
        description = str(payload.get("description") or f"HTTP {resp.status_code}")

        if error_code == 429:
            retry_after = int((payload.get("parameters") or {}).get("retry_after") or 10)
            wait_sec = retry_after + 1.5
            if raise_on_floodwait:
                raise TelegramFloodWaitError(wait_sec, f"Telegram FloodWait ({description})")
            if attempt >= max_attempts:
                raise TelegramSendError(f"Telegram FloodWait exceeded ({description})")
            if not _sleep_interruptible(wait_sec, stop_event):
                raise TelegramSendError("Stopped by user.")
            continue

        if _is_config_error(error_code, description):
            raise TelegramConfigError(f"Telegram configuration error ({chat_id}): {description}")

        if error_code >= 500 and attempt < max_attempts:
            if not _sleep_interruptible(min(30, 3 * attempt), stop_event):
                raise TelegramSendError("Stopped by user.")
            continue

        raise TelegramSendError(f"Telegram API error {error_code}: {description}")

    raise TelegramSendError("Failed to upload audio to Telegram after retries.")


def _test_single_bot(
    *,
    bot_token: str,
    main_channel_id: str,
    large_channel_id: str,
) -> dict[str, Any]:
    token = bot_token.strip()
    if not token:
        raise TelegramConfigError("Bot Token is empty.")

    base = f"https://api.telegram.org/bot{token}"
    with httpx.Client(timeout=15.0) as client:
        me_resp = client.get(f"{base}/getMe")
        me_json = me_resp.json()
        if me_resp.status_code != 200 or not me_json.get("ok"):
            raise TelegramConfigError(
                f"Invalid Bot Token: {me_json.get('description', me_resp.status_code)}"
            )
        bot_info = me_json["result"]
        bot_id = bot_info["id"]
        bot_username = bot_info.get("username", "")

        def check_channel(chat_id: str) -> dict[str, Any]:
            cid = chat_id.strip()
            if not cid:
                return {"configured": False, "ok": False, "message": "تنظیم نشده"}
            c_resp = client.get(f"{base}/getChat", params={"chat_id": cid})
            c_json = c_resp.json()
            if c_resp.status_code != 200 or not c_json.get("ok"):
                return {
                    "configured": True,
                    "ok": False,
                    "chat_id": cid,
                    "message": c_json.get("description", "Channel not accessible"),
                }
            chat = c_json["result"]
            chat_title = chat.get("title") or chat.get("username") or cid
            chat_type = chat.get("type", "")

            if chat_type in ("channel", "supergroup", "group"):
                m_resp = client.get(
                    f"{base}/getChatMember", params={"chat_id": cid, "user_id": bot_id}
                )
                m_json = m_resp.json()
                if m_resp.status_code == 200 and m_json.get("ok"):
                    member = m_json["result"]
                    status = member.get("status", "")
                    can_post = member.get("can_post_messages", True)
                    if chat_type == "channel" and (status != "administrator" or not can_post):
                        return {
                            "configured": True,
                            "ok": False,
                            "chat_id": cid,
                            "title": chat_title,
                            "message": f"ربات در «{chat_title}» ادمین نیست یا دسترسی ارسال پست ندارد (status: {status}).",
                        }

            return {
                "configured": True,
                "ok": True,
                "chat_id": cid,
                "title": chat_title,
                "message": f"متصل شد: {chat_title}",
            }

        main_res = check_channel(main_channel_id)
        large_res = check_channel(large_channel_id)

    return {
        "bot_username": f"@{bot_username}" if bot_username else str(bot_id),
        "main_channel": main_res,
        "large_channel": large_res,
    }


def send_error_alert(bot_token: str, admin_chat_id: str, text: str) -> tuple[bool, str]:
    """Send a best-effort error notification message strictly to the admin's private chat via Bot 1."""
    token = bot_token.strip()
    chat_id = admin_chat_id.strip()
    if not token or not chat_id:
        return False, "Admin Chat ID or Bot 1 Token not configured"

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    try:
        with httpx.Client(timeout=8.0) as client:
            resp = client.post(
                url,
                data={
                    "chat_id": chat_id,
                    "text": text[:4000],
                    "disable_web_page_preview": "true",
                },
            )
        payload = resp.json()
        if resp.status_code == 200 and payload.get("ok"):
            return True, "پیام تست به پیوی شما ارسال شد"
        return False, str(payload.get("description") or f"HTTP {resp.status_code}")
    except Exception as exc:
        return False, str(exc)


def test_telegram_setup(
    *,
    bot_token: str = "",
    bot_tokens: list[str] | None = None,
    main_channel_id: str,
    large_channel_id: str,
    admin_chat_id: str = "",
) -> dict[str, Any]:
    """Validate one or more bot tokens and check access/admin rights on configured channels."""
    tokens = [t.strip() for t in (bot_tokens or []) if t and t.strip()]
    if not tokens and bot_token.strip():
        tokens = [bot_token.strip()]
    if not tokens:
        raise TelegramConfigError("Bot Token is empty.")

    bots_results = [
        _test_single_bot(
            bot_token=tok,
            main_channel_id=main_channel_id,
            large_channel_id=large_channel_id,
        )
        for tok in tokens
    ]
    primary = bots_results[0]

    dm_result: dict[str, Any]
    cid = admin_chat_id.strip()
    if not cid:
        dm_result = {"configured": False, "ok": False, "message": "تنظیم نشده"}
    else:
        ok, msg = send_error_alert(tokens[0], cid, "✅ تست اتصال ربات ۱ به پیوی شما برقرار است.")
        dm_result = {"configured": True, "ok": ok, "chat_id": cid, "message": msg}

    return {
        "bot_username": primary["bot_username"],
        "main_channel": primary["main_channel"],
        "large_channel": primary["large_channel"],
        "bots": bots_results,
        "admin_dm": dm_result,
    }
