"""Latest-frame-only camera capture thread with DirectShow, MJPG, reconnect, and low-light detection."""

from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import cv2
import numpy as np

from airdeck.config import CameraConfig

logger = logging.getLogger(__name__)


@dataclass
class FramePacket:
    """Single captured frame with monotonic timestamp and metadata."""
    frame_id: int
    timestamp: float
    rgb: np.ndarray
    bgr: np.ndarray
    mean_luma: float
    low_light: bool


class CameraThread:
    """Dedicated capture thread that retains ONLY the newest frame (never queues)."""

    def __init__(
        self,
        cfg: CameraConfig,
        on_status: Optional[Callable[[bool, str], None]] = None,
    ) -> None:
        self._cfg = cfg
        self._on_status = on_status
        self._lock = threading.Lock()
        self._latest: Optional[FramePacket] = None
        self._frame_seq = 0
        self._stop_event = threading.Event()
        self._pause_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._cap: Optional[cv2.VideoCapture] = None
        self._connected = False
        self._fps = 0.0
        self._low_power = False
        # Preallocated 3-slot ring RGB buffers so MediaPipe never reads a buffer being overwritten
        self._rgb_bufs: list[Optional[np.ndarray]] = [None, None, None]
        self._buf_idx = 0
        self._force_reconnect = threading.Event()

    @property
    def connected(self) -> bool:
        return self._connected

    @property
    def fps(self) -> float:
        return self._fps

    def set_low_power(self, enabled: bool) -> None:
        """Throttle capture rate when idle/auto-paused to keep CPU < 3%."""
        self._low_power = enabled

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, name="AirDeck-Camera", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._release_capture()

    def update_config(self, cfg: CameraConfig) -> None:
        reopen = (
            cfg.device_index != self._cfg.device_index
            or cfg.width != self._cfg.width
            or cfg.height != self._cfg.height
            or cfg.fps != self._cfg.fps
            or cfg.use_mjpg != self._cfg.use_mjpg
        )
        self._cfg = cfg
        if reopen:
            self._release_capture()

    def get_latest(self, last_seen_id: int = -1) -> Optional[FramePacket]:
        """Return the latest frame if it is newer than last_seen_id."""
        with self._lock:
            if self._latest is None or self._latest.frame_id == last_seen_id:
                return None
            return self._latest

    def force_reconnect(self) -> None:
        """Request immediate camera reopen (called by pipeline watchdog on stall)."""
        self._force_reconnect.set()

    def _open_capture(self) -> bool:
        self._release_capture()
        if os.name == "nt":
            pref = self._cfg.backend.lower()
            if pref == "msmf":
                candidates = [("MSMF", cv2.CAP_MSMF), ("DirectShow", cv2.CAP_DSHOW)]
            else:
                candidates = [("DirectShow", cv2.CAP_DSHOW), ("MSMF", cv2.CAP_MSMF)]
        else:
            candidates = [("ANY", cv2.CAP_ANY)]

        cap = None
        chosen_name = ""
        for name, backend in candidates:
            c = cv2.VideoCapture(self._cfg.device_index, backend)
            if c and c.isOpened():
                cap = c
                chosen_name = name
                break
            if c:
                c.release()

        if cap is None:
            self._set_status(False, f"Camera {self._cfg.device_index} unavailable or in use.")
            return False

        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if self._cfg.use_mjpg and chosen_name == "DirectShow":
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._cfg.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._cfg.height)
        cap.set(cv2.CAP_PROP_FPS, self._cfg.fps)

        self._cap = cap
        self._set_status(True, f"Camera {self._cfg.device_index} connected ({chosen_name}).")
        return True

    def _release_capture(self) -> None:
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None
        if self._connected:
            self._set_status(False, "Camera disconnected.")

    def _set_status(self, connected: bool, msg: str) -> None:
        changed = connected != self._connected
        self._connected = connected
        if changed:
            logger.info(msg)
            if self._on_status:
                try:
                    self._on_status(connected, msg)
                except Exception:
                    pass

    def _run(self) -> None:
        fps_count = 0
        fps_t0 = time.perf_counter()
        reconnect_delay = 1.0
        last_low_power_pub = 0.0

        while not self._stop_event.is_set():
            try:
                if self._force_reconnect.is_set():
                    self._force_reconnect.clear()
                    self._release_capture()

                if self._cap is None or not self._cap.isOpened():
                    if not self._open_capture():
                        self._stop_event.wait(reconnect_delay)
                        continue
                    fps_count = 0
                    fps_t0 = time.perf_counter()

                if self._low_power:
                    # Keep draining DirectShow driver buffer via grab() so stream never stalls or lags,
                    # and only decode/publish at ~7 Hz for instant wake-up with minimal CPU.
                    if not self._cap.grab():
                        self._set_status(False, "Camera frame read failed; attempting reconnect...")
                        self._release_capture()
                        self._stop_event.wait(0.5)
                        continue
                    ts = time.perf_counter()
                    if ts - last_low_power_pub < 0.14:
                        time.sleep(0.015)
                        continue
                    last_low_power_pub = ts
                    ok, bgr = self._cap.retrieve()
                else:
                    ok, bgr = self._cap.read()
                    ts = time.perf_counter()

                if not ok or bgr is None:
                    self._set_status(False, "Camera frame read failed; attempting reconnect...")
                    self._release_capture()
                    self._stop_event.wait(0.5)
                    continue

                if self._cfg.mirror:
                    bgr = cv2.flip(bgr, 1)

                # Reuse preallocated 3-slot ring RGB buffer when shape matches
                idx = self._buf_idx
                self._buf_idx = (idx + 1) % 3
                buf = self._rgb_bufs[idx]
                if buf is None or buf.shape != bgr.shape or buf.dtype != bgr.dtype:
                    buf = np.empty_like(bgr)
                    self._rgb_bufs[idx] = buf
                buf.flags.writeable = True
                cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB, dst=buf)

                # Fast luma estimate by strided subsampling (every 16th pixel)
                sub = bgr[::16, ::16]
                mean_luma = float(0.114 * sub[:, :, 0].mean() + 0.587 * sub[:, :, 1].mean() + 0.299 * sub[:, :, 2].mean())
                low_light = mean_luma < self._cfg.low_light_luma_threshold

                with self._lock:
                    self._frame_seq += 1
                    self._latest = FramePacket(
                        frame_id=self._frame_seq,
                        timestamp=ts,
                        rgb=buf,
                        bgr=bgr,
                        mean_luma=mean_luma,
                        low_light=low_light,
                    )

                fps_count += 1
                dt = ts - fps_t0
                if dt >= 0.5:
                    self._fps = fps_count / dt
                    fps_count = 0
                    fps_t0 = ts
            except Exception as exc:
                logger.warning("Camera thread error (recovering): %s", exc)
                self._release_capture()
                self._stop_event.wait(0.5)
