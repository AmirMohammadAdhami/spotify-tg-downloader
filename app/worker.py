"""Background download & parallel multi-bot Telegram upload job manager."""

from __future__ import annotations

import threading
import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait as futures_wait
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from app.backup_matcher import parse_backup_csv_file
from app.config import ConfigManager
from app.csv_parser import TrackItem, filter_tracks, find_blocked_keyword, parse_csv_file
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
    exclude_keywords: bool = True
    mode: str = "csv"  # "csv", "retry_failed", or "artist"


DownloaderFn = Callable[..., DownloadedAudio]
SenderFn = Callable[..., object]
AlertFn = Callable[[str, str, str], object]


class JobWorker:
    """Coordinates parallel track downloads, multi-cookie failover, and parallel per-bot uploads."""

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
        self._cookie_lock = threading.Lock()
        self._bot_state_lock = threading.Lock()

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

        self._cookie_rr_idx = 0
        self._expired_cookies: set[str] = set()

        self._bot_locks: dict[str, threading.Lock] = {}
        self._bot_last_sent: dict[str, float] = {}
        self._bot_cooldowns: dict[str, float] = {}

    def notify_settings_changed(self, *, reset_expired_cookies: bool = False) -> None:
        """Signal active/paused worker to discard stale pre-fetched downloads and reload settings."""
        with self._lock:
            self._settings_epoch += 1
            active = self._state in ("running", "paused")
        if reset_expired_cookies:
            with self._cookie_lock:
                self._expired_cookies.clear()
        if active:
            self._log("INFO", "تغییرات جدید تنظیمات/کوکی ثبت شد و روی آهنگ‌های بعدی اعمال می‌شود.")

    def get_expired_cookie_slots(self) -> list[int]:
        """Return 1-based slot numbers currently marked expired."""
        expired_names: list[int] = []
        with self._cookie_lock:
            for idx, p in enumerate(self.config.cookie_slot_paths, start=1):
                if str(p) in self._expired_cookies:
                    expired_names.append(idx)
        return expired_names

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

                if options.exclude_keywords:
                    kws = settings.get_blocked_keywords_list()
                    if kws:
                        filtered_kw = [
                            t
                            for t in tracks
                            if not find_blocked_keyword(f"{t.track_name} {t.album_name}", kws)
                        ]
                        skipped_count += len(tracks) - len(filtered_kw)
                        tracks = filtered_kw

                if options.limit and options.limit > 0:
                    tracks = tracks[: options.limit]
                if not tracks:
                    raise ValueError("با فیلتر انتخاب‌شده هیچ آهنگ جدیدی برای ارسال وجود ندارد.")

            self._stop_event.clear()
            self._pause_event.clear()
            with self._cookie_lock:
                self._expired_cookies.clear()
                self._cookie_rr_idx = 0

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
        bots_cnt = len(settings.get_bot_tokens())
        cookies_cnt = len(self.config.active_cookies_paths())
        self._log(
            "INFO",
            f"شروع پردازش ({options.mode}) | {workers} ورکر دانلود | {bots_cnt} ربات ارسال | {cookies_cnt} کوکی فعال: "
            f"{len(tracks)} آهنگ در صف (رد شده قبلی: {skipped_count}).",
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

    def _pick_next_cookie(self) -> tuple[int | None, Path | None]:
        """Pick next non-expired cookie file in Round-Robin; returns (1-based slot, Path) or (None, None)."""
        available = self.config.active_cookies_paths()
        if not available:
            return None, None
        with self._cookie_lock:
            healthy = [p for p in available if str(p) not in self._expired_cookies]
            if not healthy:
                return None, None
            chosen = healthy[self._cookie_rr_idx % len(healthy)]
            self._cookie_rr_idx = (self._cookie_rr_idx + 1) % len(healthy)
            try:
                slot = self.config.cookie_slot_paths.index(chosen) + 1
            except ValueError:
                slot = 1
            return slot, chosen

    def _mark_cookie_expired(self, cookie_path: Path, slot: int | None) -> bool:
        """Mark cookie expired. Returns True if at least one other healthy cookie remains."""
        with self._cookie_lock:
            self._expired_cookies.add(str(cookie_path))
            available = self.config.active_cookies_paths()
            remaining = [p for p in available if str(p) not in self._expired_cookies]
        slot_txt = f"شماره {slot}" if slot else ""
        if remaining:
            self._log(
                "WARNING",
                f"کوکی {slot_txt} منقضی/محدود شد؛ سوییچ خودکار به کوکی بعدی ({len(remaining)} کوکی سالم باقی‌مانده).",
            )
            self._send_admin_alert(
                f"⚠️ کوکی {slot_txt} منقضی شد؛ برنامه خودکار با کوکی بعدی ادامه می‌دهد ({len(remaining)} کوکی باقی‌مانده)."
            )
            return True
        return False

    def _download_worker_task(self, item: TrackItem) -> DownloadedAudio:
        """Download a single TrackItem with automatic failover across active cookies."""
        if self._stop_event.is_set():
            raise DownloadError("Stopped by user.")

        settings = self.config.get_settings()
        available_cookies = self.config.active_cookies_paths()

        dl_kwargs: dict = {
            "temp_root": self.config.temp_dir,
            "bitrate": settings.audio_bitrate,
        }
        if self._downloader_fn is download_and_prepare_track:
            dl_kwargs["blocked_keywords"] = settings.get_blocked_keywords_list()

        if not available_cookies:
            audio = self._downloader_fn(
                item,
                cookies_path=None,
                **dl_kwargs,
            )
            if self._stop_event.is_set():
                audio.cleanup()
                raise DownloadError("Stopped by user.")
            return audio

        # Try up to len(available_cookies) times if a cookie expires mid-run
        max_cookie_tries = max(1, len(available_cookies))
        for _ in range(max_cookie_tries):
            if self._stop_event.is_set():
                raise DownloadError("Stopped by user.")
            slot, cookie_path = self._pick_next_cookie()
            if cookie_path is None:
                raise DownloadError("Sign in to confirm you're not a bot (همه کوکی‌ها منقضی شدند).")
            try:
                audio = self._downloader_fn(
                    item,
                    cookies_path=cookie_path,
                    **dl_kwargs,
                )
                if self._stop_event.is_set():
                    audio.cleanup()
                    raise DownloadError("Stopped by user.")
                return audio
            except DownloadError as exc:
                low = str(exc).lower()
                if "sign in to confirm" in low or "not a bot" in low:
                    has_more = self._mark_cookie_expired(cookie_path, slot)
                    if has_more:
                        continue
                raise

        raise DownloadError("Sign in to confirm you're not a bot (همه کوکی‌ها منقضی شدند).")

    def _get_bot_lock(self, token: str) -> threading.Lock:
        with self._bot_state_lock:
            lk = self._bot_locks.get(token)
            if lk is None:
                lk = threading.Lock()
                self._bot_locks[token] = lk
            return lk

    def _upload_worker_task(
        self,
        item: TrackItem,
        audio: DownloadedAudio,
        preferred_bot_idx: int,
    ) -> tuple[str, int, str]:
        """Upload one track using an independent per-bot lock & per-bot rate limit."""
        try:
            if self._stop_event.is_set():
                raise TelegramSendError("Stopped by user.")

            settings = self.config.get_settings()
            tokens = settings.get_bot_tokens()
            if not tokens:
                raise TelegramConfigError("هیچ Telegram Bot Token تنظیم نشده است.")

            if len(tokens) == 1:
                tok = tokens[0]
                bot_lock = self._get_bot_lock(tok)
                with bot_lock:
                    with self._bot_state_lock:
                        last_t = self._bot_last_sent.get(tok)
                    if last_t is not None:
                        wait_s = settings.delay_seconds - (time.monotonic() - last_t)
                        if wait_s > 0:
                            if not _sleep_interruptible(wait_s, self._stop_event):
                                raise TelegramSendError("Stopped by user.")
                    res = self._sender_fn(
                        bot_token=tok,
                        main_channel_id=settings.main_channel_id,
                        large_channel_id=settings.large_channel_id,
                        size_threshold_mb=settings.size_threshold_mb,
                        item=item,
                        audio=audio,
                        stop_event=self._stop_event,
                    )
                    with self._bot_state_lock:
                        self._bot_last_sent[tok] = time.monotonic()
                return res.target_channel, res.file_size_bytes, ""

            # Multi-bot parallel upload: each bot enforces delay_seconds only for itself
            last_fw_err: TelegramFloodWaitError | None = None
            for _round in range(2):
                now = time.monotonic()
                ordered_indices = [
                    (preferred_bot_idx + off) % len(tokens) for off in range(len(tokens))
                ]
                with self._bot_state_lock:
                    ready_indices = [
                        i
                        for i in ordered_indices
                        if self._bot_cooldowns.get(tokens[i], 0.0) <= now
                    ]
                    if not ready_indices:
                        earliest_idx = min(
                            ordered_indices,
                            key=lambda i: self._bot_cooldowns.get(tokens[i], 0.0),
                        )
                        wait_cd = max(
                            0.0, self._bot_cooldowns.get(tokens[earliest_idx], 0.0) - now
                        )
                    else:
                        earliest_idx = ready_indices[0]
                        wait_cd = 0.0

                if not ready_indices and wait_cd > 0:
                    if not _sleep_interruptible(wait_cd, self._stop_event):
                        raise TelegramSendError("Stopped by user.")
                    ready_indices = [earliest_idx]

                for chosen_i in ready_indices:
                    tok = tokens[chosen_i]
                    bot_lock = self._get_bot_lock(tok)
                    with bot_lock:
                        with self._bot_state_lock:
                            last_t = self._bot_last_sent.get(tok)
                        if last_t is not None:
                            wait_s = settings.delay_seconds - (time.monotonic() - last_t)
                            if wait_s > 0:
                                if not _sleep_interruptible(wait_s, self._stop_event):
                                    raise TelegramSendError("Stopped by user.")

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
                            with self._bot_state_lock:
                                self._bot_last_sent[tok] = time.monotonic()
                            return res.target_channel, res.file_size_bytes, f" | ربات {chosen_i + 1}"
                        except TelegramFloodWaitError as fw:
                            last_fw_err = fw
                            with self._bot_state_lock:
                                self._bot_cooldowns[tok] = time.monotonic() + fw.retry_after
                            self._log(
                                "WARNING",
                                f"ربات {chosen_i + 1} محدودیت موقت ({fw.retry_after:.0f}s) گرفت؛ سوییچ به ربات دیگر...",
                            )

            raise last_fw_err or TelegramSendError("All bots hit FloodWait.")
        finally:
            audio.cleanup()

    def _run_loop(self, tracks: list[TrackItem]) -> None:
        with self._lock:
            active_epoch = self._settings_epoch
        num_workers = max(1, min(6, self.config.get_settings().download_workers))
        num_bots = max(1, len(self.config.get_settings().get_bot_tokens()))

        track_iter = iter(enumerate(tracks, start=1))
        has_more_tracks = True
        dl_pending: dict[Future[DownloadedAudio], tuple[int, TrackItem, int]] = {}
        up_pending: dict[Future[tuple[str, int, str]], tuple[int, TrackItem]] = {}
        bot_rr_idx = 0
        consecutive_bot_blocks = 0

        dl_pool = ThreadPoolExecutor(max_workers=num_workers, thread_name_prefix="dl-worker")
        up_pool = ThreadPoolExecutor(max_workers=num_bots, thread_name_prefix="tg-upload")
        try:
            def submit_downloads() -> None:
                nonlocal has_more_tracks
                # Cap buffered items so server disk never fills up
                max_uploads_buffered = max(2, num_bots * 2)
                while (
                    has_more_tracks
                    and len(dl_pending) < num_workers
                    and len(up_pending) < max_uploads_buffered
                    and not self._stop_event.is_set()
                    and not self._pause_event.is_set()
                ):
                    try:
                        next_idx, next_item = next(track_iter)
                    except StopIteration:
                        has_more_tracks = False
                        break
                    fut = dl_pool.submit(self._download_worker_task, next_item)
                    dl_pending[fut] = (next_idx, next_item, active_epoch)

            def refresh_if_settings_changed() -> None:
                nonlocal active_epoch, num_workers, num_bots, dl_pool, up_pool
                with self._lock:
                    current_epoch = self._settings_epoch
                if current_epoch == active_epoch:
                    return

                active_epoch = current_epoch
                new_settings = self.config.get_settings()
                new_workers = max(1, min(6, new_settings.download_workers))
                new_bots = max(1, len(new_settings.get_bot_tokens()))

                stale_items: list[tuple[int, TrackItem]] = []
                for s_fut, (s_idx, s_item, _) in list(dl_pending.items()):
                    dl_pending.pop(s_fut, None)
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
                    dl_pool.shutdown(wait=True, cancel_futures=True)
                    num_workers = new_workers
                    dl_pool = ThreadPoolExecutor(
                        max_workers=num_workers, thread_name_prefix="dl-worker"
                    )

                if new_bots != num_bots:
                    up_pool.shutdown(wait=True)
                    num_bots = new_bots
                    up_pool = ThreadPoolExecutor(
                        max_workers=num_bots, thread_name_prefix="tg-upload"
                    )

                for s_idx, s_item in stale_items:
                    if self._stop_event.is_set():
                        break
                    fut = dl_pool.submit(self._download_worker_task, s_item)
                    dl_pending[fut] = (s_idx, s_item, active_epoch)

            submit_downloads()

            while dl_pending or up_pending or (has_more_tracks and not self._stop_event.is_set()):
                if not self._wait_if_paused():
                    break
                if self._stop_event.is_set():
                    break

                refresh_if_settings_changed()
                submit_downloads()
                if not dl_pending and not up_pending:
                    if not has_more_tracks or self._stop_event.is_set():
                        break
                    continue

                all_futs: list[Future] = list(dl_pending.keys()) + list(up_pending.keys())
                done_set: set[Future] = set()
                while not self._stop_event.is_set() and not self._pause_event.is_set():
                    done_set, _ = futures_wait(
                        all_futs, timeout=0.25, return_when=FIRST_COMPLETED
                    )
                    if done_set:
                        break

                if self._stop_event.is_set():
                    break
                if self._pause_event.is_set():
                    continue

                for fut in done_set:
                    if self._stop_event.is_set():
                        break

                    if fut in dl_pending:
                        idx, item, item_epoch = dl_pending.pop(fut)
                        label = f"[#{item.row_number}] {item.artists_display} - {item.track_name}"
                        audio: DownloadedAudio | None = None
                        try:
                            try:
                                audio = fut.result()
                            except DownloadError:
                                with self._lock:
                                    latest_epoch = self._settings_epoch
                                if latest_epoch == item_epoch or self._stop_event.is_set():
                                    raise
                                refresh_if_settings_changed()
                                if self._stop_event.is_set():
                                    break
                                audio = self._download_worker_task(item)

                            with self._lock:
                                latest_epoch = self._settings_epoch
                            if latest_epoch != item_epoch:
                                audio.cleanup()
                                audio = None
                                refresh_if_settings_changed()
                                if self._stop_event.is_set():
                                    break
                                audio = self._download_worker_task(item)

                            with self._lock:
                                self._current_track = label
                                self._current_step = (
                                    f"در حال آپلود موازی ({idx}/{len(tracks)} | {num_workers} دانلود / {num_bots} ربات)"
                                )

                            chosen_bot = bot_rr_idx
                            bot_rr_idx = (bot_rr_idx + 1) % max(1, num_bots)
                            up_fut = up_pool.submit(self._upload_worker_task, item, audio, chosen_bot)
                            up_pending[up_fut] = (idx, item)
                            audio = None  # ownership transferred to _upload_worker_task
                        except (DownloadError, Exception) as exc:
                            if audio is not None:
                                audio.cleanup()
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
                                if consecutive_bot_blocks >= 3 or "همه کوکی‌ها منقضی شدند" in err_msg:
                                    with self._lock:
                                        if self._state == "running":
                                            self._pause_event.set()
                                            self._state = "paused"
                                            self._pause_started_at = time.monotonic()
                                            self._current_step = "متوقف موقت: نیاز به cookies.txt جدید"
                                    self._log(
                                        "WARNING",
                                        "یوتیوب خطای Bot Check داد و کوکی سالمی نمانده است. صف خودکار Pause شد — cookies.txt جدید آپلود و Resume کنید.",
                                    )
                                    self._send_admin_alert(
                                        "⚠️ توقف موقت خودکار (Pause):\nکوکی‌های یوتیوب منقضی شدند. لطفاً cookies.txt جدید آپلود کرده و Resume بزنید."
                                    )
                                    consecutive_bot_blocks = 0
                            else:
                                consecutive_bot_blocks = 0

                        submit_downloads()

                    elif fut in up_pending:
                        idx, item = up_pending.pop(fut)
                        label = f"[#{item.row_number}] {item.artists_display} - {item.track_name}"
                        try:
                            target_channel, file_size_bytes, bot_lbl = fut.result()
                            size_mb = file_size_bytes / (1024 * 1024)
                            self.db.mark_sent(
                                item,
                                target_channel=target_channel,
                                file_size_bytes=file_size_bytes,
                            )
                            with self._lock:
                                self._processed_count += 1
                                if target_channel == "large":
                                    self._sent_large_count += 1
                                else:
                                    self._sent_main_count += 1
                            self._log(
                                "SUCCESS",
                                f"ارسال شد ({target_channel}, {size_mb:.1f} MB{bot_lbl}): {label}",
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
                        except (TelegramSendError, Exception) as exc:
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

                        submit_downloads()

            if self._stop_event.is_set():
                self._log("WARNING", "پردازش متوقف شد.")
            else:
                self._log(
                    "SUCCESS",
                    f"پایان صف ارسال! موفق (اصلی: {self._sent_main_count} | >۲۰MB: {self._sent_large_count}) | ناموفق: {self._failed_count}",
                )
        finally:
            for f in dl_pending:
                f.cancel()
            dl_pool.shutdown(wait=True, cancel_futures=True)
            for f in dl_pending:
                if f.done() and not f.cancelled():
                    try:
                        leftover = f.result()
                        if leftover is not None:
                            leftover.cleanup()
                    except Exception:
                        pass

            up_pool.shutdown(wait=True, cancel_futures=True)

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
                "expired_cookie_slots": self.get_expired_cookie_slots(),
            }
