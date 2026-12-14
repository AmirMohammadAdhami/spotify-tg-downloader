"""Background download & Telegram upload job manager with parallel download pool."""

from __future__ import annotations

import threading
import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait as futures_wait
from dataclasses import dataclass
from typing import Callable

from app.backup_matcher import parse_backup_csv_file
from app.config import ConfigManager
from app.csv_parser import TrackItem, filter_tracks, parse_csv_file
from app.db import StateDB
from app.downloader import DownloadedAudio, DownloadError, download_and_prepare_track
from app.telegram_sender import (
    TelegramConfigError,
    TelegramFloodWaitError,
    TelegramSendError,
    _sleep_interruptible,
    send_audio_to_telegram,
    send_error_alert,
)


@dataclass
class JobFilterOptions:
    """Selection filters for a run."""

    start_row: int | None = None
    end_row: int | None = None
    limit: int | None = None
    search: str = ""
    skip_sent: bool = True
    exclude_backup: bool = True
    mode: str = "csv"  # "csv", "retry_failed", or "artist"


DownloaderFn = Callable[..., DownloadedAudio]
SenderFn = Callable[..., object]
AlertFn = Callable[[str, str, str], object]


class JobWorker:
    """Coordinates parallel track downloads with ordered, rate-limited Telegram uploads."""

    def __init__(
        self,
        config: ConfigManager,
        db: StateDB,
        *,
        downloader_fn: DownloaderFn = download_and_prepare_track,
        sender_fn: SenderFn = send_audio_to_telegram,
        alert_fn: AlertFn = send_error_alert,
    ) -> None:
        self.config = config
        self.db = db
        self._downloader_fn = downloader_fn
        self._sender_fn = sender_fn
        self._alert_fn = alert_fn

        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._pause_event = threading.Event()

        self._state = "idle"  # idle | running | paused | stopping
        self._mode = "csv"
        self._total_selected = 0
        self._matched_count = 0
        self._skipped_count = 0
        self._processed_count = 0
        self._sent_main_count = 0
        self._sent_large_count = 0
        self._failed_count = 0
        self._current_track = ""
        self._current_step = ""
        self._last_error = ""
        self._started_at: float | None = None
        self._paused_seconds = 0.0
        self._pause_started_at: float | None = None
        self._settings_epoch = 0

    def notify_settings_changed(self) -> None:
        """Signal active/paused worker to discard stale pre-fetched downloads and reload settings."""
        with self._lock:
            self._settings_epoch += 1
            active = self._state in ("running", "paused")
        if active:
            self._log("INFO", "تغییرات جدید تنظیمات/کوکی ثبت شد و روی آهنگ‌های بعدی اعمال می‌شود.")

    def _log(self, level: str, message: str) -> None:
        self.db.add_log(level, message)

    def _send_admin_alert(self, message: str) -> None:
        """Send error alert strictly via Bot 1 to admin_chat_id (never to channels)."""
        settings = self.config.get_settings()
        bot1_token = settings.telegram_bot_token.strip()
        admin_chat_id = settings.admin_chat_id.strip()
        if not bot1_token or not admin_chat_id:
            return
        try:
            self._alert_fn(bot1_token, admin_chat_id, message)
        except Exception:
            pass

    def start(
        self,
        options: JobFilterOptions,
        *,
        custom_tracks: list[TrackItem] | None = None,
        custom_matched: int | None = None,
        custom_skipped: int = 0,
    ) -> dict:
        with self._lock:
            if self._thread and self._thread.is_alive():
                raise RuntimeError("A job is already running or paused.")

            settings = self.config.get_settings()
            if not settings.get_bot_tokens():
                raise ValueError("ابتدا حداقل یک Telegram Bot Token را در تنظیمات ذخیره کنید.")
            if not settings.main_channel_id.strip():
                raise ValueError("ابتدا آیدی چنل اصلی (Main Channel ID) را در تنظیمات ذخیره کنید.")

            if options.mode == "artist":
                tracks = list(custom_tracks or [])
                if options.limit and options.limit > 0:
                    tracks = tracks[: options.limit]
                if not tracks:
                    raise ValueError("هیچ آهنگ جدیدی برای ارسال پیدا نشد.")
                matched_count = custom_matched if custom_matched is not None else len(tracks) + custom_skipped
                skipped_count = custom_skipped
            elif options.mode == "retry_failed":
                tracks = self.db.get_failed_track_items()
                if not tracks:
                    raise ValueError("هیچ آهنگ ناموفقی برای تلاش مجدد وجود ندارد.")
                matched_count = len(tracks)
                skipped_count = 0
                if options.limit and options.limit > 0:
                    tracks = tracks[: options.limit]
            else:
                if not self.config.csv_path.exists():
                    raise ValueError("ابتدا فایل CSV اسپاتیفای را آپلود کنید.")
                all_tracks = parse_csv_file(self.config.csv_path)
                sent_uris = self.db.get_sent_uris() if options.skip_sent else set()
                preview = filter_tracks(
                    all_tracks,
                    start_row=options.start_row,
                    end_row=options.end_row,
                    limit=None,
                    search=options.search,
                    skip_uris=sent_uris,
                )
                tracks = preview.to_process
                matched_count = preview.matched_range_search
                skipped_count = preview.skipped_already_sent

                if options.exclude_backup and self.config.backup_csv_path.exists():
                    backup_idx = parse_backup_csv_file(self.config.backup_csv_path)
                    filtered_tracks = [t for t in tracks if not backup_idx.contains_item(t)]
                    skipped_count += len(tracks) - len(filtered_tracks)
                    tracks = filtered_tracks

                if options.limit and options.limit > 0:
                    tracks = tracks[: options.limit]
                if not tracks:
                    raise ValueError("با فیلتر انتخاب‌شده هیچ آهنگ جدیدی برای ارسال وجود ندارد.")

            self._stop_event.clear()
            self._pause_event.clear()
            self._state = "running"
            self._mode = options.mode
            self._total_selected = len(tracks)
            self._matched_count = matched_count
            self._skipped_count = skipped_count
            self._processed_count = 0
            self._sent_main_count = 0
            self._sent_large_count = 0
            self._failed_count = 0
            self._current_track = ""
            self._current_step = "در حال آماده‌سازی..."
            self._last_error = ""
            self._started_at = time.monotonic()
            self._paused_seconds = 0.0
            self._pause_started_at = None

            self._thread = threading.Thread(
                target=self._run_loop, args=(tracks,), daemon=True, name="spotify-tg-worker"
            )
            self._thread.start()

        workers = settings.download_workers
        self._log(
            "INFO",
            f"شروع پردازش ({options.mode}) با {workers} ورکر دانلود هم‌زمان: "
            f"{len(tracks)} آهنگ در صف ارسال (رد شده قبلی: {skipped_count}).",
        )
        return self.get_status()

    def pause(self) -> dict:
        with self._lock:
            if self._state == "running":
                self._pause_event.set()
                self._state = "paused"
                self._pause_started_at = time.monotonic()
                self._current_step = "متوقف موقت (Paused)"
        self._log("WARNING", "پردازش به صورت موقت متوقف (Pause) شد.")
        return self.get_status()

    def resume(self) -> dict:
        with self._lock:
            if self._state == "paused":
                if self._pause_started_at is not None:
                    self._paused_seconds += time.monotonic() - self._pause_started_at
                    self._pause_started_at = None
                self._pause_event.clear()
                self._state = "running"
                self._current_step = "ادامه پردازش..."
        self._log("INFO", "پردازش از ادامه از سر گرفته شد.")
        return self.get_status()

    def stop(self) -> dict:
        with self._lock:
            if self._state in ("running", "paused"):
                self._stop_event.set()
                self._pause_event.clear()
                self._state = "stopping"
                self._current_step = "در حال توقف..."
        self._log("WARNING", "درخواست توقف کامل ارسال شد...")
        return self.get_status()

    def wait_until_idle(self, timeout: float = 10.0) -> None:
        thread = self._thread
        if thread and thread.is_alive():
            thread.join(timeout=timeout)

    def _wait_if_paused(self) -> bool:
        """Block while paused; returns False if stopped."""
        while self._pause_event.is_set():
            if self._stop_event.is_set():
                return False
            time.sleep(0.25)
        return not self._stop_event.is_set()

    def _download_worker_task(self, item: TrackItem) -> DownloadedAudio:
        """Executed inside the download ThreadPoolExecutor for a single unique TrackItem."""
        if self._stop_event.is_set():
            raise DownloadError("Stopped by user.")

        settings = self.config.get_settings()
        cookies_path = self.config.active_cookies_path()
        audio = self._downloader_fn(
            item,
            temp_root=self.config.temp_dir,
            bitrate=settings.audio_bitrate,
            cookies_path=cookies_path,
        )
        if self._stop_event.is_set():
            audio.cleanup()
            raise DownloadError("Stopped by user.")
        return audio

    def _run_loop(self, tracks: list[TrackItem]) -> None:
        with self._lock:
            active_epoch = self._settings_epoch
        num_workers = max(1, min(6, self.config.get_settings().download_workers))
        track_iter = iter(enumerate(tracks, start=1))
        # Map active Future -> (idx, TrackItem, submit_epoch)
        pending: dict[Future[DownloadedAudio], tuple[int, TrackItem, int]] = {}
        last_send_finished_at: float | None = None
        consecutive_bot_blocks = 0
        bot_rr_idx = 0
        bot_cooldowns: dict[str, float] = {}

        pool = ThreadPoolExecutor(max_workers=num_workers, thread_name_prefix="dl-worker")
        try:
            def submit_until_full() -> None:
                while (
                    len(pending) < num_workers
                    and not self._stop_event.is_set()
                    and not self._pause_event.is_set()
                ):
                    try:
                        next_idx, next_item = next(track_iter)
                    except StopIteration:
                        break
                    fut = pool.submit(self._download_worker_task, next_item)
                    pending[fut] = (next_idx, next_item, active_epoch)

            def refresh_if_settings_changed() -> None:
                nonlocal active_epoch, num_workers, pool
                with self._lock:
                    current_epoch = self._settings_epoch
                if current_epoch == active_epoch:
                    return

                active_epoch = current_epoch
                new_workers = max(1, min(6, self.config.get_settings().download_workers))

                # Cancel/drain stale pre-fetched items and re-queue them with updated config/cookies
                stale_items: list[tuple[int, TrackItem]] = []
                for s_fut, (s_idx, s_item, _) in list(pending.items()):
                    pending.pop(s_fut, None)
                    s_fut.cancel()
                    if not s_fut.cancelled():
                        try:
                            stale_audio = s_fut.result(timeout=15.0)
                            if stale_audio is not None:
                                stale_audio.cleanup()
                        except Exception:
                            pass
                    stale_items.append((s_idx, s_item))

                if new_workers != num_workers:
                    pool.shutdown(wait=True, cancel_futures=True)
                    num_workers = new_workers
                    pool = ThreadPoolExecutor(max_workers=num_workers, thread_name_prefix="dl-worker")

                for s_idx, s_item in stale_items:
                    if self._stop_event.is_set():
                        break
                    fut = pool.submit(self._download_worker_task, s_item)
                    pending[fut] = (s_idx, s_item, active_epoch)

            submit_until_full()

            while pending:
                if not self._wait_if_paused():
                    break
                if self._stop_event.is_set():
                    break

                refresh_if_settings_changed()
                submit_until_full()
                if not pending:
                    break

                # Wait for whichever download finishes first (no head-of-line blocking)
                done_set: set[Future[DownloadedAudio]] = set()
                while not self._stop_event.is_set() and not self._pause_event.is_set():
                    done_set, _ = futures_wait(
                        pending.keys(), timeout=0.25, return_when=FIRST_COMPLETED
                    )
                    if done_set:
                        break

                if self._stop_event.is_set():
                    break
                if self._pause_event.is_set():
                    continue

                fut = next(iter(done_set))
                idx, item, item_epoch = pending.pop(fut)
                # Immediately queue the next track on the freed worker
                submit_until_full()

                label = f"[#{item.row_number}] {item.artists_display} - {item.track_name}"
                with self._lock:
                    self._current_track = label
                    self._current_step = (
                        f"آماده‌سازی برای ارسال ({idx}/{len(tracks)} | {num_workers} ورکر هم‌زمان)"
                    )

                audio: DownloadedAudio | None = None
                try:
                    try:
                        audio = fut.result()
                    except DownloadError:
                        # If cookies/settings were updated while this pre-fetched future failed, retry once with new settings
                        with self._lock:
                            latest_epoch = self._settings_epoch
                        if latest_epoch == item_epoch or self._stop_event.is_set():
                            raise
                        if not self._wait_if_paused():
                            break
                        refresh_if_settings_changed()
                        if self._stop_event.is_set():
                            break
                        with self._lock:
                            self._current_step = f"تلاش مجدد با تنظیمات/کوکی جدید ({idx}/{len(tracks)})"
                        audio = self._download_worker_task(item)

                    if self._stop_event.is_set() or audio is None:
                        break
                    if not self._wait_if_paused():
                        break

                    # If settings or cookies changed while this track was downloading, re-download with fresh settings
                    with self._lock:
                        latest_epoch = self._settings_epoch
                    if latest_epoch != item_epoch:
                        audio.cleanup()
                        audio = None
                        refresh_if_settings_changed()
                        if self._stop_event.is_set():
                            break
                        with self._lock:
                            self._current_step = f"دانلود مجدد با تنظیمات/کوکی جدید ({idx}/{len(tracks)})"
                        audio = self._download_worker_task(item)

                    settings = self.config.get_settings()

                    # Enforce strictly >= delay_seconds between consecutive Telegram uploads
                    if last_send_finished_at is not None:
                        elapsed_since_last = time.monotonic() - last_send_finished_at
                        remaining_wait = settings.delay_seconds - elapsed_since_last
                        if remaining_wait > 0:
                            with self._lock:
                                self._current_step = (
                                    f"انتظار {remaining_wait:.1f} ثانیه (محدودیت نرخ تلگرام)..."
                                )
                            if not _sleep_interruptible(remaining_wait, self._stop_event):
                                break
                            if not self._wait_if_paused():
                                break

                    size_mb = audio.file_size_bytes / (1024 * 1024)
                    target_name = (
                        "چنل >۲۰MB"
                        if audio.file_size_bytes > int(settings.size_threshold_mb * 1024 * 1024)
                        else "چنل اصلی"
                    )
                    with self._lock:
                        self._current_step = f"در حال ارسال به {target_name} ({size_mb:.1f} MB)"

                    tokens = settings.get_bot_tokens()
                    if not tokens:
                        raise TelegramConfigError("هیچ Telegram Bot Token تنظیم نشده است.")

                    res = None
                    used_bot_label = ""
                    if len(tokens) == 1:
                        res = self._sender_fn(
                            bot_token=tokens[0],
                            main_channel_id=settings.main_channel_id,
                            large_channel_id=settings.large_channel_id,
                            size_threshold_mb=settings.size_threshold_mb,
                            item=item,
                            audio=audio,
                            stop_event=self._stop_event,
                        )
                    else:
                        last_fw_err: TelegramFloodWaitError | None = None
                        for attempt_round in range(2):
                            now = time.monotonic()
                            ordered_indices = [
                                (bot_rr_idx + off) % len(tokens) for off in range(len(tokens))
                            ]
                            ready_indices = [
                                i for i in ordered_indices if bot_cooldowns.get(tokens[i], 0.0) <= now
                            ]
                            if not ready_indices:
                                earliest_idx = min(
                                    ordered_indices, key=lambda i: bot_cooldowns.get(tokens[i], 0.0)
                                )
                                wait_s = max(0.0, bot_cooldowns.get(tokens[earliest_idx], 0.0) - now)
                                if wait_s > 0:
                                    with self._lock:
                                        self._current_step = f"هر دو ربات در انتظار FloodWait ({wait_s:.0f}s)..."
                                    if not _sleep_interruptible(wait_s, self._stop_event):
                                        raise TelegramSendError("Stopped by user.")
                                ready_indices = [earliest_idx]

                            for chosen_i in ready_indices:
                                tok = tokens[chosen_i]
                                kwargs = {
                                    "bot_token": tok,
                                    "main_channel_id": settings.main_channel_id,
                                    "large_channel_id": settings.large_channel_id,
                                    "size_threshold_mb": settings.size_threshold_mb,
                                    "item": item,
                                    "audio": audio,
                                    "stop_event": self._stop_event,
                                }
                                if self._sender_fn is send_audio_to_telegram:
                                    kwargs["raise_on_floodwait"] = True
                                try:
                                    res = self._sender_fn(**kwargs)
                                    bot_rr_idx = (chosen_i + 1) % len(tokens)
                                    used_bot_label = f" | ربات {chosen_i + 1}"
                                    break
                                except TelegramFloodWaitError as fw:
                                    last_fw_err = fw
                                    bot_cooldowns[tok] = time.monotonic() + fw.retry_after
                                    self._log(
                                        "WARNING",
                                        f"ربات {chosen_i + 1} محدودیت موقت ({fw.retry_after:.0f}s) گرفت؛ استفاده از ربات دیگر...",
                                    )
                            if res is not None:
                                break
                        if res is None:
                            raise last_fw_err or TelegramSendError("All bots hit FloodWait.")

                    last_send_finished_at = time.monotonic()

                    self.db.mark_sent(
                        item,
                        target_channel=res.target_channel,
                        file_size_bytes=res.file_size_bytes,
                    )
                    with self._lock:
                        self._processed_count += 1
                        if res.target_channel == "large":
                            self._sent_large_count += 1
                        else:
                            self._sent_main_count += 1

                    self._log(
                        "SUCCESS",
                        f"ارسال شد ({res.target_channel}, {size_mb:.1f} MB{used_bot_label}): {label}",
                    )
                    consecutive_bot_blocks = 0
                except TelegramConfigError as exc:
                    msg = str(exc)
                    with self._lock:
                        self._last_error = msg
                    self._log("ERROR", f"خطای تنظیمات تلگرام — توقف خودکار: {msg}")
                    self._send_admin_alert(f"🚨 خطای تنظیمات تلگرام — توقف خودکار:\n{msg}")
                    self._stop_event.set()
                    break
                except (DownloadError, TelegramSendError, Exception) as exc:
                    if self._stop_event.is_set():
                        break
                    err_msg = str(exc) or exc.__class__.__name__
                    self.db.mark_failed(item, error_message=err_msg)
                    with self._lock:
                        self._processed_count += 1
                        self._failed_count += 1
                        self._last_error = f"{label}: {err_msg}"
                    self._log("ERROR", f"ناموفق {label} -> {err_msg}")
                    self._send_admin_alert(f"❌ ناموفق {label}\nعلت: {err_msg}")

                    low_err = err_msg.lower()
                    if "sign in to confirm" in low_err or "not a bot" in low_err:
                        consecutive_bot_blocks += 1
                        if consecutive_bot_blocks >= 3:
                            with self._lock:
                                if self._state == "running":
                                    self._pause_event.set()
                                    self._state = "paused"
                                    self._pause_started_at = time.monotonic()
                                    self._current_step = "متوقف موقت: نیاز به cookies.txt جدید"
                            self._log(
                                "WARNING",
                                "یوتیوب ۳ بار پیاپی خطای Bot Check داد. صف خودکار Pause شد — لطفاً cookies.txt جدید (از پنجره Incognito) آپلود کرده و دکمه Resume را بزنید.",
                            )
                            self._send_admin_alert(
                                "⚠️ توقف موقت خودکار (Pause):\nیوتیوب ۳ بار پیاپی خطای Bot Check داد. لطفاً cookies.txt جدید آپلود کرده و Resume بزنید."
                            )
                            consecutive_bot_blocks = 0
                    else:
                        consecutive_bot_blocks = 0
                finally:
                    if audio is not None:
                        audio.cleanup()

            if self._stop_event.is_set():
                self._log("WARNING", "پردازش متوقف شد.")
            else:
                self._log(
                    "SUCCESS",
                    f"پایان صف ارسال! موفق (اصلی: {self._sent_main_count} | >۲۰MB: {self._sent_large_count}) | ناموفق: {self._failed_count}",
                )
        finally:
            # Cancel unstarted futures, wait for running downloads, and clean up any remaining temp dirs
            for f in pending:
                f.cancel()
            pool.shutdown(wait=True, cancel_futures=True)
            for f in pending:
                if f.done() and not f.cancelled():
                    try:
                        leftover = f.result()
                        if leftover is not None:
                            leftover.cleanup()
                    except Exception:
                        pass

            with self._lock:
                self._state = "idle"
                self._pause_event.clear()
                self._stop_event.clear()
                self._current_track = ""
                self._current_step = "آماده"
                self._pause_started_at = None

    def get_status(self) -> dict:
        with self._lock:
            total = self._total_selected
            processed = self._processed_count
            percent = round((processed / total) * 100, 1) if total > 0 else 0.0

            elapsed = 0.0
            eta = None
            if self._started_at is not None and self._state != "idle":
                paused_extra = (
                    (time.monotonic() - self._pause_started_at)
                    if self._pause_started_at is not None
                    else 0.0
                )
                elapsed = max(0.0, time.monotonic() - self._started_at - self._paused_seconds - paused_extra)
                if processed > 0 and total > processed:
                    avg_per_item = elapsed / processed
                    eta = round(avg_per_item * (total - processed))

            return {
                "state": self._state,
                "mode": self._mode,
                "total_selected": total,
                "matched_count": self._matched_count,
                "skipped_count": self._skipped_count,
                "processed_count": processed,
                "sent_main_count": self._sent_main_count,
                "sent_large_count": self._sent_large_count,
                "failed_count": self._failed_count,
                "percent": percent,
                "elapsed_seconds": round(elapsed),
                "eta_seconds": eta,
                "current_track": self._current_track,
                "current_step": self._current_step,
                "last_error": self._last_error,
            }
