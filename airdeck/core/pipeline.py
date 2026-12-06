"""Thread-safe real-time pipeline orchestrating Camera -> Inference -> Filters -> GestureEngine -> Adapters."""

from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import dataclass
from typing import Callable, Dict, Optional

import numpy as np
import psutil

from airdeck.adapters.base import AdapterManager
from airdeck.config import AirDeckConfig
from airdeck.core.calibration import CalibrationSession, CalibrationStep
from airdeck.core.camera import CameraThread, FramePacket
from airdeck.core.gesture_engine import GestureEngine
from airdeck.core.hand_state import TwoHandTracker
from airdeck.core.tracker import HandTrackerBackend, create_tracker_backend
from airdeck.core.types import EngineOutput, FilteredHand, GestureEvent, GestureState, HandSide, Mode, PerfMetrics

logger = logging.getLogger(__name__)


@dataclass
class PipelineSnapshot:
    """Immutable-ish snapshot passed to the UI thread."""
    timestamp: float
    hands: Dict[HandSide, FilteredHand]
    engine: EngineOutput
    metrics: PerfMetrics
    preview_bgr: Optional[np.ndarray] = None


class AirDeckPipeline:
    """Runs camera + inference + gesture engine off the UI thread with adaptive throttling."""

    def __init__(
        self,
        cfg: AirDeckConfig,
        adapter_manager: AdapterManager,
        synthetic: bool = False,
        on_snapshot: Optional[Callable[[PipelineSnapshot], None]] = None,
        on_camera_status: Optional[Callable[[bool, str], None]] = None,
    ) -> None:
        self._cfg = cfg
        self._adapters = adapter_manager
        self._synthetic = synthetic
        self._on_snapshot = on_snapshot
        self._on_camera_status = on_camera_status

        self._camera = CameraThread(cfg.camera, on_status=self._handle_camera_status)
        self._backend: HandTrackerBackend = create_tracker_backend(cfg.tracker, synthetic=synthetic)
        self._two_hand = TwoHandTracker(
            cfg.filters,
            cfg.hand_state,
            mirror=cfg.camera.mirror,
            baseline_hand_size=cfg.calibration.hand_size_baseline,
        )
        self._engine = GestureEngine(
            cfg.gesture,
            cfg.hand_state,
            mode=Mode(cfg.adapters.active_mode),
        )
        self.calibration = CalibrationSession()

        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._state_lock = threading.RLock()
        self._latest_snapshot: Optional[PipelineSnapshot] = None

        self._tracking_active = True
        self._auto_paused = False
        self._last_hand_seen_ts = time.perf_counter()
        self._last_interp_ts = 0.0
        self._last_frame_rx_ts = time.perf_counter()
        self._proc = psutil.Process(os.getpid())
        self._last_sys_poll_ts = 0.0
        self._cpu_pct = 0.0
        self._ram_mb = 0.0
        self._camera_msg = "Initializing..."

    def _handle_camera_status(self, connected: bool, msg: str) -> None:
        self._camera_msg = msg
        if self._on_camera_status:
            self._on_camera_status(connected, msg)

    @property
    def engine(self) -> GestureEngine:
        return self._engine

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        if self.is_running:
            return
        self._stop_event.clear()
        if not self._synthetic:
            self._camera.start()
        self._thread = threading.Thread(target=self._run, name="AirDeck-Pipeline", daemon=True)
        self._thread.start()
        logger.info("AirDeck pipeline started (synthetic=%s).", self._synthetic)

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.5)
        self._camera.stop()
        self._adapters.release_all()
        self._backend.close()
        logger.info("AirDeck pipeline stopped.")

    def set_tracking_active(self, active: bool) -> None:
        with self._state_lock:
            self._tracking_active = active
            if not active:
                self._adapters.release_all()
            self._camera.set_low_power(not active)

    def toggle_pause(self) -> bool:
        with self._state_lock:
            new_paused = not self._engine.paused
            self._engine.set_paused(new_paused)
            if new_paused:
                self._adapters.release_all()
            return new_paused

    def emergency_stop(self) -> None:
        with self._state_lock:
            self._engine.set_paused(True)
            self._adapters.release_all()

    def set_mode(self, mode: Mode) -> None:
        with self._state_lock:
            self._engine.set_mode(mode)
            self._adapters.set_mode(mode)
            self._cfg.adapters.active_mode = mode.value

    def reset_tracker(self) -> None:
        """Reset tracking filters, wake from auto-pause, and reinitialize backend safely."""
        with self._state_lock:
            self._auto_paused = False
            self._last_hand_seen_ts = time.perf_counter()
            self._camera.set_low_power(False)
            for tr in self._two_hand.trackers.values():
                tr.reset()
            self._engine.set_paused(False)
            if not self._synthetic:
                self._camera.force_reconnect()

    def apply_config(self, cfg: AirDeckConfig) -> None:
        with self._state_lock:
            self._cfg = cfg
            self._camera.update_config(cfg.camera)
            self._two_hand.update_configs(
                cfg.filters,
                cfg.hand_state,
                mirror=cfg.camera.mirror,
                baseline_hand_size=cfg.calibration.hand_size_baseline,
            )
            self._engine.update_configs(cfg.gesture, cfg.hand_state)
            self._adapters.update_config(cfg)

    def get_latest_snapshot(self) -> Optional[PipelineSnapshot]:
        with self._lock:
            return self._latest_snapshot

    def predict_hands_for_hud(self, timestamp: float) -> Dict[HandSide, tuple[float, float]]:
        """Return velocity-predicted fingertip positions for 60 FPS HUD interpolation."""
        out: Dict[HandSide, tuple[float, float]] = {}
        for side, tr in self._two_hand.trackers.items():
            pred = tr.predict_index_tip(timestamp)
            if pred is not None:
                out[side] = (float(pred[0]), float(pred[1]))
        return out

    def _maybe_interpolate_cursor(self, now: float) -> None:
        """Emit 60 Hz interpolated OS cursor updates between 30 Hz camera frames while pointing."""
        if self._auto_paused or self._engine.paused or not self._cfg.filters.enable_prediction:
            return
        if now - self._last_interp_ts < 0.015:
            return
        snap = self.get_latest_snapshot()
        if snap is None:
            return
        if snap.engine.state != GestureState.POINTING or snap.engine.precision_active or snap.engine.radial_menu_open:
            return
        if self._engine.mode not in (Mode.DESKTOP, Mode.MODELLING_3D, Mode.PRESENTATION):
            return
        if now - snap.timestamp > 0.045:
            return

        dom_side = HandSide.RIGHT if self._cfg.hand_state.dominant_hand == "right" else HandSide.LEFT
        if not snap.hands[dom_side].visible:
            other = HandSide.LEFT if dom_side == HandSide.RIGHT else HandSide.RIGHT
            if snap.hands[other].visible:
                dom_side = other
            else:
                return
        hand = snap.hands[dom_side]
        if hand.is_held or hand.pinching or hand.pre_pinching:
            return
        pred = self._two_hand.trackers[dom_side].predict_index_tip(now)
        if pred is None:
            return

        ar = self._cfg.gesture.active_region
        nx = max(0.0, min(1.0, (float(pred[0]) - ar.x_min) / max(0.05, ar.x_max - ar.x_min)))
        ny = max(0.0, min(1.0, (float(pred[1]) - ar.y_min) / max(0.05, ar.y_max - ar.y_min)))
        if abs(nx - snap.engine.cursor_x) + abs(ny - snap.engine.cursor_y) < self._cfg.gesture.dead_zone:
            return
        self._last_interp_ts = now
        interp_out = EngineOutput(
            timestamp=now,
            state=snap.engine.state,
            mode=snap.engine.mode,
            axis_lock=snap.engine.axis_lock,
            precision_active=snap.engine.precision_active,
            paused=False,
            dwell_progress=snap.engine.dwell_progress,
            dwell_triggered=False,
            radial_menu_open=False,
            cursor_x=nx,
            cursor_y=ny,
            events=[GestureEvent(action="cursor_move", cursor_x=nx, cursor_y=ny)],
        )
        with self._state_lock:
            self._adapters.dispatch(interp_out)

    def _run(self) -> None:
        last_frame_id = -1
        frame_counter = 0
        skip_mode = False
        overload_streak = 0
        inf_ema = 0.0
        skipped_frames = 0
        last_detections = []
        consecutive_errors = 0

        fps_count = 0
        inf_count = 0
        fps_t0 = time.perf_counter()
        pipe_fps = 0.0
        inf_fps = 0.0
        synthetic_rgb = np.zeros((480, 640, 3), dtype=np.uint8)
        self._last_frame_rx_ts = time.perf_counter()

        while not self._stop_event.is_set():
            try:
                if not self._tracking_active:
                    self._stop_event.wait(0.05)
                    continue

                loop_start = time.perf_counter()
                packet: Optional[FramePacket] = None

                if self._synthetic:
                    frame_counter += 1
                    ts = loop_start
                    low_light = False
                    rgb = synthetic_rgb
                    bgr = None
                else:
                    packet = self._camera.get_latest(last_frame_id)
                    if packet is None:
                        # Watchdog: recover if camera reports connected but delivers no frames for >4s
                        if (
                            self._camera.connected
                            and (loop_start - self._last_frame_rx_ts) > 4.0
                        ):
                            logger.warning("Camera frame stall (>4s) detected; forcing reconnect.")
                            self._last_frame_rx_ts = loop_start
                            self._camera.force_reconnect()
                        else:
                            self._maybe_interpolate_cursor(loop_start)
                        time.sleep(0.002)
                        continue
                    self._last_frame_rx_ts = loop_start
                    last_frame_id = packet.frame_id
                    frame_counter += 1
                    ts = packet.timestamp
                    low_light = packet.low_light
                    rgb = packet.rgb
                    bgr = packet.bgr if self._cfg.ui.preview_enabled else None

                # Adaptive frame skipping using smoothed EMA (skips 1 in 3 frames only under sustained overload)
                run_inference = True
                if self._cfg.tracker.adaptive_skip and skip_mode and (frame_counter % 3 == 0):
                    run_inference = False
                    skipped_frames += 1

                inf_ms = 0.0
                if run_inference:
                    t_inf0 = time.perf_counter()
                    detections = self._backend.detect(rgb, ts)
                    inf_ms = (time.perf_counter() - t_inf0) * 1000.0
                    inf_ema = inf_ms if inf_ema == 0.0 else (0.8 * inf_ema + 0.2 * inf_ms)
                    last_detections = detections
                    inf_count += 1

                    if self._cfg.tracker.adaptive_skip:
                        budget = self._cfg.tracker.frame_budget_ms
                        if inf_ema > budget * 1.15:
                            overload_streak += 1
                            if overload_streak >= 6:
                                skip_mode = True
                        elif inf_ema < budget * 0.95:
                            overload_streak = 0
                            skip_mode = False
                else:
                    detections = last_detections

                # Only reject ultra-garbage detections in extreme low light (do not drop tilted/pinching hands)
                if low_light:
                    detections = [d for d in detections if d.score >= 0.35]

                with self._state_lock:
                    hands = self._two_hand.update(detections, ts)
                    any_hand = hands[HandSide.LEFT].visible or hands[HandSide.RIGHT].visible

                    # Auto-pause on prolonged idle (zero hands) -> near-zero inference CPU
                    if any_hand:
                        self._last_hand_seen_ts = ts
                        if self._auto_paused:
                            self._auto_paused = False
                            self._camera.set_low_power(False)
                            logger.info("Hand detected: auto-resuming from idle.")
                    else:
                        idle_sec = ts - self._last_hand_seen_ts
                        if not self._auto_paused and idle_sec >= self._cfg.ui.auto_pause_idle_sec:
                            self._auto_paused = True
                            self._camera.set_low_power(True)
                            self._adapters.release_all()
                            logger.info("No hand detected for %.1fs: entering low-power auto-pause.", idle_sec)

                    # Calibration wizard feed if active
                    if self.calibration.step not in (CalibrationStep.IDLE, CalibrationStep.COMPLETE):
                        dom_side = HandSide.RIGHT if self._cfg.hand_state.dominant_hand == "right" else HandSide.LEFT
                        self.calibration.feed(hands[dom_side])

                    engine_out = self._engine.tick(hands, ts)

                    for ev in engine_out.events:
                        if ev.action == "radial_mode_selected":
                            self._adapters.set_mode(self._engine.mode)
                            self._cfg.adapters.active_mode = self._engine.mode.value

                    # Dispatch to active output adapter (unless calibrating or paused)
                    if (
                        not engine_out.paused
                        and not self._auto_paused
                        and self.calibration.step in (CalibrationStep.IDLE, CalibrationStep.COMPLETE)
                    ):
                        self._adapters.dispatch(engine_out)

                consecutive_errors = 0
                now = time.perf_counter()
                latency_ms = (now - ts) * 1000.0

                fps_count += 1
                dt_fps = now - fps_t0
                if dt_fps >= 1.0:
                    pipe_fps = fps_count / dt_fps
                    inf_fps = inf_count / dt_fps
                    fps_count = 0
                    inf_count = 0
                    fps_t0 = now

                if now - self._last_sys_poll_ts >= 1.0:
                    self._last_sys_poll_ts = now
                    try:
                        self._cpu_pct = self._proc.cpu_percent(interval=None) / max(1, psutil.cpu_count() or 1)
                        self._ram_mb = self._proc.memory_info().rss / (1024.0 * 1024.0)
                    except Exception:
                        pass

                metrics = PerfMetrics(
                    camera_fps=30.0 if self._synthetic else self._camera.fps,
                    inference_fps=inf_fps,
                    pipeline_fps=pipe_fps,
                    latency_ms=latency_ms,
                    inference_ms=inf_ms,
                    cpu_percent=self._cpu_pct,
                    ram_mb=self._ram_mb,
                    skipped_frames=skipped_frames,
                    low_light=low_light,
                    camera_connected=True if self._synthetic else self._camera.connected,
                    auto_paused=self._auto_paused,
                    effects_tier=self._cfg.ui.effects_tier,
                )

                snap = PipelineSnapshot(
                    timestamp=ts,
                    hands=hands,
                    engine=engine_out,
                    metrics=metrics,
                    preview_bgr=bgr,
                )
                with self._lock:
                    self._latest_snapshot = snap

                if self._on_snapshot:
                    try:
                        self._on_snapshot(snap)
                    except Exception:
                        pass

                if self._synthetic:
                    elapsed = time.perf_counter() - loop_start
                    sleep_s = max(0.0, (1.0 / 30.0) - elapsed)
                    if sleep_s > 0:
                        time.sleep(sleep_s)

            except Exception as exc:
                consecutive_errors += 1
                logger.exception("Pipeline loop error #%d (recovering): %s", consecutive_errors, exc)
                try:
                    self._adapters.release_all()
                except Exception:
                    pass
                if consecutive_errors >= 5 and not self._synthetic:
                    logger.warning("Reinitializing tracker backend after repeated errors...")
                    try:
                        self._backend.close()
                    except Exception:
                        pass
                    try:
                        self._backend = create_tracker_backend(self._cfg.tracker, synthetic=self._synthetic)
                    except Exception as be_exc:
                        logger.error("Failed to recreate tracker backend: %s", be_exc)
                    consecutive_errors = 0
                self._stop_event.wait(0.1)
