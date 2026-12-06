"""Pure-logic GestureEngine state machine (no UI or OS dependencies, fully unit-testable)."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from airdeck.config import GestureConfig, HandStateConfig
from airdeck.core.types import (
    AxisLock,
    EngineOutput,
    FilteredHand,
    GestureEvent,
    GestureState,
    HandSide,
    Mode,
    TwoHandVisualInfo,
)


def _clamp01(v: float) -> float:
    return max(0.0, min(1.0, v))


class GestureEngine:
    """Deterministic state machine turning FilteredHands into GestureEvents."""

    def __init__(
        self,
        gesture_cfg: GestureConfig,
        hs_cfg: HandStateConfig,
        mode: Mode = Mode.DESKTOP,
    ) -> None:
        self._cfg = gesture_cfg
        self._hs_cfg = hs_cfg
        self.mode = mode
        self.state = GestureState.IDLE
        self.axis_lock = AxisLock.FREE
        self.paused = False

        # Clutch & delta anchors
        self._clutch_active = False
        self._clutch_anchor = np.zeros(3, dtype=np.float32)
        self._prev_action_pos: Optional[np.ndarray] = None
        self._pinch_start_pos = np.zeros(3, dtype=np.float32)
        self._pinch_moved = False

        # Two-hand transform anchors
        self._two_hand_active = False
        self._th_prev_dist = 0.0
        self._th_prev_angle = 0.0
        self._th_prev_mid = np.zeros(3, dtype=np.float32)
        self._th_init_dist = 0.0
        self._th_init_angle = 0.0
        self._th_prev_left = np.zeros(3, dtype=np.float32)
        self._th_prev_right = np.zeros(3, dtype=np.float32)
        self._th_orbit_mode = False

        # Scroll anchor & hysteresis
        self._prev_scroll_y: Optional[float] = None
        self._two_finger_frames: int = 0
        self._last_scroll_ts: float = -10.0

        # Dwell tracking
        self._dwell_anchor: Optional[Tuple[float, float]] = None
        self._dwell_start_ts: float = 0.0
        self._dwell_fired: bool = False

        # Swipe / discrete gesture cooldowns & rising edges
        self._last_swipe_ts: float = -10.0
        self._last_pinch_active_ts: float = -10.0
        self._swipe_streak: int = 0
        self._swipe_dir: str = ""
        self._swipe_start_palm: Optional[np.ndarray] = None
        self._prev_pinky_up: bool = False
        self._prev_thumbs_up: bool = False
        self._last_thumbs_ts: float = -10.0
        self._prev_palms_dist: Optional[float] = None
        self._prev_palms_z: Optional[float] = None
        self._last_two_palm_ts: float = -10.0

        # Global pause hold (both fists for 1s)
        self._pause_hold_start: Optional[float] = None
        self._pause_toggled_this_hold: bool = False

        # Radial menu summon (open palm hold)
        self.radial_menu_open: bool = False
        self._radial_menu_pos: Tuple[float, float] = (0.5, 0.5)
        self._radial_hold_start: Optional[float] = None
        self._radial_anchor: Optional[Tuple[float, float]] = None

        # Smooth cursor state with spatial deadband + relative precision anchor
        self._cursor_x: float = 0.5
        self._cursor_y: float = 0.5
        self._cursor_initialized: bool = False
        self._prev_raw_cx: Optional[float] = None
        self._prev_raw_cy: Optional[float] = None

    def update_configs(self, gesture_cfg: GestureConfig, hs_cfg: HandStateConfig) -> None:
        self._cfg = gesture_cfg
        self._hs_cfg = hs_cfg

    def set_mode(self, mode: Mode) -> None:
        self.mode = mode
        self.radial_menu_open = False
        self._reset_clutches()

    def set_paused(self, paused: bool) -> None:
        self.paused = paused
        self.state = GestureState.PAUSED if paused else GestureState.IDLE
        if paused:
            self.radial_menu_open = False
            self._reset_clutches()

    def _reset_clutches(self) -> None:
        self._clutch_active = False
        self._two_hand_active = False
        self._th_orbit_mode = False
        self._prev_action_pos = None
        self._prev_scroll_y = None
        self._dwell_anchor = None
        self._prev_raw_cx = None
        self._prev_raw_cy = None
        self._swipe_streak = 0
        self._swipe_dir = ""
        self._swipe_start_palm = None

    def _map_active_region(self, x: float, y: float) -> Tuple[float, float]:
        ar = self._cfg.active_region
        w = max(0.05, ar.x_max - ar.x_min)
        h = max(0.05, ar.y_max - ar.y_min)
        nx = _clamp01((x - ar.x_min) / w)
        ny = _clamp01((y - ar.y_min) / h)
        return nx, ny

    def _apply_axis_lock(self, dx: float, dy: float, dz: float) -> Tuple[float, float, float]:
        if self.axis_lock == AxisLock.X:
            return dx, 0.0, 0.0
        if self.axis_lock == AxisLock.Y:
            return 0.0, dy, 0.0
        if self.axis_lock == AxisLock.Z:
            return 0.0, 0.0, dz
        return dx, dy, dz

    def _apply_deadzone(self, val: float) -> float:
        dz = self._cfg.dead_zone
        if abs(val) < dz:
            return 0.0
        return val - math.copysign(dz, val)

    def tick(self, hands: Dict[HandSide, FilteredHand], timestamp: float) -> EngineOutput:
        dom_side = HandSide.RIGHT if self._hs_cfg.dominant_hand == "right" else HandSide.LEFT
        mod_side = HandSide.LEFT if dom_side == HandSide.RIGHT else HandSide.RIGHT
        dom = hands[dom_side]
        mod = hands[mod_side]

        # Single-hand convenience: if only one hand is visible, let it act as the active hand
        if not dom.visible and mod.visible:
            dom, mod = mod, dom
            dom_side, mod_side = mod_side, dom_side

        events: List[GestureEvent] = []
        chips: Dict[HandSide, str] = {}
        two_hand_vis = TwoHandVisualInfo()

        # 1. Global Pause / Resume gesture (both fists held for pause_hold_ms)
        pause_progress = 0.0
        if dom.visible and mod.visible and dom.is_fist and mod.is_fist and not dom.is_held and not mod.is_held:
            if self._pause_hold_start is None:
                self._pause_hold_start = timestamp
                self._pause_toggled_this_hold = False
            elapsed_ms = (timestamp - self._pause_hold_start) * 1000.0
            pause_progress = _clamp01(elapsed_ms / max(100.0, self._cfg.pause_hold_ms))
            if elapsed_ms >= self._cfg.pause_hold_ms and not self._pause_toggled_this_hold:
                self._pause_toggled_this_hold = True
                self.set_paused(not self.paused)
                events.append(GestureEvent(action="pause_toggled", value=1.0 if self.paused else 0.0))
        else:
            self._pause_hold_start = None
            self._pause_toggled_this_hold = False

        if self.paused:
            self.state = GestureState.PAUSED
            return EngineOutput(
                timestamp=timestamp,
                state=self.state,
                mode=self.mode,
                axis_lock=self.axis_lock,
                precision_active=False,
                paused=True,
                dwell_progress=0.0,
                dwell_triggered=False,
                radial_menu_open=False,
                pause_hold_progress=pause_progress,
                events=events,
            )

        # 2. Modifier hand: Axis Lock cycle (pinky up rising edge) & Precision Mode (fist)
        precision_active = False
        if mod.visible and not mod.is_held:
            if mod.is_pinky_up_only and not self._prev_pinky_up:
                order = [AxisLock.FREE, AxisLock.X, AxisLock.Y, AxisLock.Z]
                self.axis_lock = order[(order.index(self.axis_lock) + 1) % len(order)]
                events.append(GestureEvent(action="axis_lock_changed", axis_lock=self.axis_lock, label=self.axis_lock.value))
            self._prev_pinky_up = mod.is_pinky_up_only

            if mod.is_fist and not (dom.visible and dom.is_fist):
                precision_active = True
                chips[mod_side] = "PRECISION"
            elif mod.is_pinky_up_only:
                chips[mod_side] = f"AXIS:{self.axis_lock.value}"
        else:
            self._prev_pinky_up = False

        gain = self._cfg.precision_gain if precision_active else self._cfg.gain

        # 3. Check Two-Hand Pinch Transform (sync window <= 150ms)
        both_pinching = dom.visible and mod.visible and dom.pinching and mod.pinching
        if both_pinching:
            sync_diff_ms = abs(dom.pinch_start_ts - mod.pinch_start_ts) * 1000.0
            if self._two_hand_active or sync_diff_ms <= self._hs_cfg.two_hand_sync_window_ms:
                return self._handle_two_hand_pinch(
                    dom, mod, timestamp, gain, precision_active, events, chips
                )
        else:
            if self._two_hand_active:
                self._two_hand_active = False
                events.append(GestureEvent(action="transform_end"))

        # 4. Two-hand open-palm gestures (pull apart = explode, push forward = throw/reset)
        if dom.visible and mod.visible and dom.is_open_palm and mod.is_open_palm:
            dist = float(np.linalg.norm(dom.palm_center[:2] - mod.palm_center[:2]))
            avg_z = 0.5 * (dom.filtered_z + mod.filtered_z)
            if self._prev_palms_dist is not None and (timestamp - self._last_two_palm_ts) * 1000.0 > 700.0:
                dd = dist - self._prev_palms_dist
                dz = avg_z - (self._prev_palms_z or avg_z)
                if dd > 0.045:
                    self._last_two_palm_ts = timestamp
                    events.append(GestureEvent(action="both_palms_pull", value=dd))
                    chips[dom_side] = "EXPAND"
                    chips[mod_side] = "EXPAND"
                elif dz < -0.045:
                    self._last_two_palm_ts = timestamp
                    events.append(GestureEvent(action="both_palms_push", value=-dz))
                    chips[dom_side] = "SEND"
                    chips[mod_side] = "SEND"
            self._prev_palms_dist = dist
            self._prev_palms_z = avg_z
        else:
            self._prev_palms_dist = None
            self._prev_palms_z = None

        # 5. Single dominant hand gestures
        if not dom.visible:
            if self._clutch_active:
                self._clutch_active = False
                events.append(GestureEvent(action="pinch_end", cursor_x=self._cursor_x, cursor_y=self._cursor_y))
            self._prev_action_pos = None
            self._prev_scroll_y = None
            self._dwell_anchor = None
            self._radial_hold_start = None
            self._cursor_initialized = False
            self._prev_raw_cx = None
            self._prev_raw_cy = None
            self._swipe_streak = 0
            self._swipe_dir = ""
            self._swipe_start_palm = None
            self.state = GestureState.IDLE
            return EngineOutput(
                timestamp=timestamp,
                state=self.state,
                mode=self.mode,
                axis_lock=self.axis_lock,
                precision_active=precision_active,
                paused=False,
                dwell_progress=0.0,
                dwell_triggered=False,
                radial_menu_open=self.radial_menu_open,
                radial_menu_pos=self._radial_menu_pos,
                events=events,
                two_hand_visual=two_hand_vis,
                active_gesture_chips=chips,
            )

        # Map cursor position from stabilized anchor (or index_tip) through active region
        anchor_pt = dom.cursor_anchor if dom.cursor_anchor is not None else dom.index_tip
        cx, cy = self._map_active_region(float(anchor_pt[0]), float(anchor_pt[1]))
        if not self._cursor_initialized and (dom.is_index_point or dom.is_open_palm or dom.fingers_up[1]):
            self._cursor_x, self._cursor_y = cx, cy

        # Radial menu summon: require BOTH palms open & steady (never trap single-hand desktop use)
        radial_progress = 0.0
        if dom.visible and mod.visible and dom.is_open_palm and mod.is_open_palm and not dom.is_held:
            if self._radial_hold_start is None:
                self._radial_hold_start = timestamp
                self._radial_anchor = (cx, cy)
            elif math.hypot(cx - self._radial_anchor[0], cy - self._radial_anchor[1]) < 0.04:
                elapsed_ms = (timestamp - self._radial_hold_start) * 1000.0
                radial_progress = _clamp01(elapsed_ms / max(100.0, self._cfg.radial_summon_hold_ms))
                if elapsed_ms >= self._cfg.radial_summon_hold_ms:
                    self.radial_menu_open = not self.radial_menu_open
                    self._radial_menu_pos = (cx, cy)
                    self._radial_hold_start = timestamp + 1.2  # cooldown
                    events.append(
                        GestureEvent(
                            action="radial_menu_toggled",
                            cursor_x=cx,
                            cursor_y=cy,
                            value=1.0 if self.radial_menu_open else 0.0,
                        )
                    )
            else:
                self._radial_hold_start = timestamp
                self._radial_anchor = (cx, cy)
        else:
            self._radial_hold_start = None
            if self.radial_menu_open and math.hypot(cx - self._radial_menu_pos[0], cy - self._radial_menu_pos[1]) > 0.25:
                self.radial_menu_open = False

        # Track pinch/click activity timestamp so swipe never misfires during or right after clicking
        if dom.pinching or dom.pre_pinching or dom.pinch_just_started or dom.pinch_just_ended or dom.right_pinch_just_started:
            self._last_pinch_active_ts = timestamp

        # Right-click (thumb + middle pinch)
        if dom.right_pinch_just_started and not dom.pinching:
            events.append(GestureEvent(action="right_click", cursor_x=self._cursor_x, cursor_y=self._cursor_y))
            chips[dom_side] = "R-CLICK"

        # Thumbs up (confirm)
        if dom.is_thumbs_up and not self._prev_thumbs_up and (timestamp - self._last_thumbs_ts) * 1000.0 > 700.0:
            self._last_thumbs_ts = timestamp
            events.append(GestureEvent(action="thumbs_up"))
            chips[dom_side] = "CONFIRM"
        self._prev_thumbs_up = dom.is_thumbs_up

        # Intentional full-open-palm swipe (uses palm velocity + sustained displacement; suppressed around clicks)
        pinch_cool_ok = (timestamp - self._last_pinch_active_ts) * 1000.0 > 450.0
        scroll_cool_ok = (timestamp - self._last_scroll_ts) * 1000.0 > 350.0
        if (
            dom.is_full_open_palm
            and not dom.is_held
            and not dom.pinching
            and not dom.pre_pinching
            and not self.radial_menu_open
            and pinch_cool_ok
            and scroll_cool_ok
        ):
            pvel = dom.palm_velocity if dom.palm_velocity is not None else dom.velocity
            vx, vy = float(pvel[0]), float(pvel[1])
            speed = math.hypot(vx, vy)
            if speed >= self._cfg.swipe_velocity_threshold and (timestamp - self._last_swipe_ts) * 1000.0 > self._cfg.swipe_cooldown_ms:
                if abs(vx) >= abs(vy):
                    cand_dir = "swipe_right" if vx > 0 else "swipe_left"
                else:
                    cand_dir = "swipe_down" if vy > 0 else "swipe_up"

                if cand_dir == self._swipe_dir and self._swipe_start_palm is not None:
                    self._swipe_streak += 1
                else:
                    self._swipe_dir = cand_dir
                    self._swipe_streak = 1
                    self._swipe_start_palm = dom.palm_center[:2].copy()

                if self._swipe_streak >= 2 and self._swipe_start_palm is not None:
                    disp = dom.palm_center[:2] - self._swipe_start_palm
                    axis_disp = abs(float(disp[0])) if cand_dir in ("swipe_left", "swipe_right") else abs(float(disp[1]))
                    if axis_disp >= 0.10:
                        self._last_swipe_ts = timestamp
                        self._swipe_streak = 0
                        self._swipe_dir = ""
                        self._swipe_start_palm = None
                        events.append(GestureEvent(action=cand_dir, dx=vx, dy=vy))
                        chips[dom_side] = cand_dir.upper()
            else:
                self._swipe_streak = 0
                self._swipe_dir = ""
                self._swipe_start_palm = None
        else:
            self._swipe_streak = 0
            self._swipe_dir = ""
            self._swipe_start_palm = None

        # Radial menu interactive selection on pinch
        if self.radial_menu_open and dom.pinch_just_started:
            mx, my = self._radial_menu_pos
            deg = (math.degrees(math.atan2(cy - my, cx - mx)) + 90.0) % 360.0
            wedge_idx = int(deg // 60.0) % 6
            self.radial_menu_open = False
            self._clutch_active = False
            modes = (Mode.DESKTOP, Mode.MODELLING_3D, Mode.PRESENTATION, Mode.MEDIA)
            if wedge_idx < 4:
                self.set_mode(modes[wedge_idx])
                events.append(GestureEvent(action="radial_mode_selected", value=float(wedge_idx), label=modes[wedge_idx].value))
            elif wedge_idx == 4:
                self.set_paused(True)
                events.append(GestureEvent(action="pause_toggled", value=1.0))
            return EngineOutput(
                timestamp=timestamp,
                state=self.state,
                mode=self.mode,
                axis_lock=self.axis_lock,
                precision_active=precision_active,
                paused=self.paused,
                dwell_progress=0.0,
                dwell_triggered=False,
                radial_menu_open=False,
                radial_menu_pos=self._radial_menu_pos,
                cursor_x=self._cursor_x,
                cursor_y=self._cursor_y,
                events=events,
                two_hand_visual=two_hand_vis,
                active_gesture_chips=chips,
            )

        # Pinch (click / drag / 3D clutch move)
        dwell_progress = 0.0
        dwell_triggered = False

        if dom.pinching:
            self.state = GestureState.PRECISION if precision_active else GestureState.PINCHING
            chips[dom_side] = "PINCH"
            self._prev_scroll_y = None
            self._dwell_anchor = None

            pos = np.array([cx, cy, dom.filtered_z], dtype=np.float32)
            if dom.pinch_just_started or not self._clutch_active:
                self._clutch_active = True
                self._clutch_anchor = pos.copy()
                self._pinch_start_pos = pos.copy()
                self._prev_action_pos = pos.copy()
                self._pinch_moved = False
                if not self._cursor_initialized:
                    self._cursor_x, self._cursor_y = cx, cy
                    self._cursor_initialized = True
                events.append(GestureEvent(action="pinch_start", cursor_x=self._cursor_x, cursor_y=self._cursor_y))
            else:
                prev = self._prev_action_pos if self._prev_action_pos is not None else pos
                dx = self._apply_deadzone(float(pos[0] - prev[0])) * gain
                dy = self._apply_deadzone(float(pos[1] - prev[1])) * gain
                dz = self._apply_deadzone(float(pos[2] - prev[2])) * gain
                dx, dy, dz = self._apply_axis_lock(dx, dy, dz)
                if math.hypot(float(pos[0] - self._pinch_start_pos[0]), float(pos[1] - self._pinch_start_pos[1])) > 0.025:
                    self._pinch_moved = True
                self._prev_action_pos = pos.copy()
                if self._pinch_moved:
                    self._cursor_x = _clamp01(self._cursor_x + dx)
                    self._cursor_y = _clamp01(self._cursor_y + dy)
                if dx != 0.0 or dy != 0.0 or dz != 0.0:
                    events.append(
                        GestureEvent(
                            action="pinch_move",
                            dx=dx,
                            dy=dy,
                            dz=dz,
                            cursor_x=self._cursor_x,
                            cursor_y=self._cursor_y,
                            axis_lock=self.axis_lock,
                            precision=precision_active,
                        )
                    )
        else:
            if self._clutch_active:
                self._clutch_active = False
                is_click = not self._pinch_moved
                events.append(
                    GestureEvent(
                        action="pinch_click" if is_click else "pinch_end",
                        cursor_x=self._cursor_x,
                        cursor_y=self._cursor_y,
                    )
                )

            # Fist grab / clutch: 3D orbit in MODELLING_3D, neutral cursor-rest clutch in DESKTOP
            if dom.is_fist:
                self._dwell_anchor = None
                self._prev_raw_cx = None
                self._prev_raw_cy = None
                if self.mode == Mode.MODELLING_3D:
                    self.state = GestureState.PRECISION if precision_active else GestureState.LOCKED
                    chips[dom_side] = "ORBIT"
                    pos = np.array([cx, cy, dom.filtered_z], dtype=np.float32)
                    if self._prev_action_pos is None:
                        self._prev_action_pos = pos
                    else:
                        dx = self._apply_deadzone(float(pos[0] - self._prev_action_pos[0])) * gain
                        dy = self._apply_deadzone(float(pos[1] - self._prev_action_pos[1])) * gain
                        dz = self._apply_deadzone(float(pos[2] - self._prev_action_pos[2])) * gain
                        dx, dy, dz = self._apply_axis_lock(dx, dy, dz)
                        self._prev_action_pos = pos
                        if dx != 0.0 or dy != 0.0 or dz != 0.0:
                            events.append(
                                GestureEvent(
                                    action="grab_move",
                                    dx=dx,
                                    dy=dy,
                                    dz=dz,
                                    cursor_x=cx,
                                    cursor_y=cy,
                                    axis_lock=self.axis_lock,
                                    precision=precision_active,
                                )
                            )
                else:
                    self.state = GestureState.IDLE
                    chips[dom_side] = "CLUTCH"
                    self._prev_action_pos = None
            elif dom.is_two_fingers:
                self._two_finger_frames += 1
                self._prev_raw_cx = None
                self._prev_raw_cy = None
                if self._two_finger_frames >= 2:
                    self._last_scroll_ts = timestamp
                    self.state = GestureState.SCROLLING
                    chips[dom_side] = "SCROLL"
                    self._prev_action_pos = None
                    self._dwell_anchor = None
                    if self._prev_scroll_y is not None:
                        dy = self._apply_deadzone(cy - self._prev_scroll_y)
                        if dy != 0.0:
                            events.append(
                                GestureEvent(
                                    action="scroll",
                                    scroll_delta=-dy * self._cfg.scroll_gain * gain,
                                    cursor_x=cx,
                                    cursor_y=cy,
                                )
                            )
                    self._prev_scroll_y = cy
            elif dom.is_index_point or (
                self.mode in (Mode.DESKTOP, Mode.PRESENTATION)
                and (dom.is_open_palm or dom.fingers_up[1])
                and not dom.is_fist
            ):
                self._two_finger_frames = 0
                self.state = GestureState.PRECISION if precision_active else GestureState.POINTING
                chips[dom_side] = "POINT"
                self._prev_action_pos = None
                self._prev_scroll_y = None

                emit_move = False
                if not self._cursor_initialized:
                    self._cursor_x, self._cursor_y = cx, cy
                    self._cursor_initialized = True
                    self._prev_raw_cx, self._prev_raw_cy = cx, cy
                    emit_move = True
                elif dom.pre_pinching:
                    # Pre-pinch aim lock: freeze cursor during thumb-index closure so click hits target cleanly
                    self._prev_raw_cx, self._prev_raw_cy = cx, cy
                elif not dom.is_held:
                    if precision_active:
                        if self._prev_raw_cx is None or self._prev_raw_cy is None:
                            self._prev_raw_cx, self._prev_raw_cy = cx, cy
                        raw_dx = cx - self._prev_raw_cx
                        raw_dy = cy - self._prev_raw_cy
                        if math.hypot(raw_dx, raw_dy) >= self._cfg.dead_zone * 0.5:
                            p_gain = self._cfg.precision_gain
                            self._cursor_x = _clamp01(self._cursor_x + raw_dx * p_gain)
                            self._cursor_y = _clamp01(self._cursor_y + raw_dy * p_gain)
                            self._prev_raw_cx, self._prev_raw_cy = cx, cy
                            emit_move = True
                    else:
                        self._prev_raw_cx, self._prev_raw_cy = cx, cy
                        dist = math.hypot(cx - self._cursor_x, cy - self._cursor_y)
                        if dist >= self._cfg.dead_zone:
                            # Direct 1:1 attachment to central hand anchor (no elastic lag/slide-back)
                            self._cursor_x = cx
                            self._cursor_y = cy
                            emit_move = True

                if emit_move:
                    events.append(
                        GestureEvent(
                            action="cursor_move",
                            cursor_x=self._cursor_x,
                            cursor_y=self._cursor_y,
                            precision=precision_active,
                        )
                    )
                # Dwell-select check against stabilized cursor (if enabled)
                if self._cfg.dwell_enabled:
                    sx, sy = self._cursor_x, self._cursor_y
                    if self._dwell_anchor is None:
                        self._dwell_anchor = (sx, sy)
                        self._dwell_start_ts = timestamp
                        self._dwell_fired = False
                    else:
                        dist_d = math.hypot(sx - self._dwell_anchor[0], sy - self._dwell_anchor[1])
                        if dist_d <= self._cfg.dwell_radius:
                            elapsed_ms = (timestamp - self._dwell_start_ts) * 1000.0
                            dwell_progress = _clamp01(elapsed_ms / max(100.0, self._cfg.dwell_time_ms))
                            if elapsed_ms >= self._cfg.dwell_time_ms and not self._dwell_fired:
                                self._dwell_fired = True
                                dwell_triggered = True
                                events.append(GestureEvent(action="dwell_select", cursor_x=sx, cursor_y=sy))
                        else:
                            self._dwell_anchor = (sx, sy)
                            self._dwell_start_ts = timestamp
                            self._dwell_fired = False
                else:
                    self._dwell_anchor = None
            else:
                self._two_finger_frames = 0
                self.state = GestureState.IDLE
                self._prev_action_pos = None
                self._prev_scroll_y = None
                self._dwell_anchor = None
                self._prev_raw_cx = None
                self._prev_raw_cy = None

        return EngineOutput(
            timestamp=timestamp,
            state=self.state,
            mode=self.mode,
            axis_lock=self.axis_lock,
            precision_active=precision_active,
            paused=False,
            dwell_progress=dwell_progress,
            dwell_triggered=dwell_triggered,
            radial_menu_open=self.radial_menu_open,
            radial_menu_pos=self._radial_menu_pos,
            cursor_x=self._cursor_x,
            cursor_y=self._cursor_y,
            radial_summon_progress=radial_progress,
            pause_hold_progress=pause_progress,
            events=events,
            two_hand_visual=two_hand_vis,
            active_gesture_chips=chips,
        )

    def _handle_two_hand_pinch(
        self,
        dom: FilteredHand,
        mod: FilteredHand,
        timestamp: float,
        gain: float,
        precision_active: bool,
        events: List[GestureEvent],
        chips: Dict[HandSide, str],
    ) -> EngineOutput:
        self.state = GestureState.TWO_HAND_TRANSFORM
        l_pos = mod.index_tip
        r_pos = dom.index_tip
        vec = r_pos[:2] - l_pos[:2]
        dist = max(0.01, float(math.hypot(float(vec[0]), float(vec[1]))))
        angle = float(math.atan2(float(vec[1]), float(vec[0])))
        mid = 0.5 * (l_pos + r_pos)

        if not self._two_hand_active:
            self._two_hand_active = True
            self._th_prev_dist = dist
            self._th_init_dist = dist
            self._th_prev_angle = angle
            self._th_init_angle = angle
            self._th_prev_mid = mid.copy()
            self._th_prev_left = l_pos.copy()
            self._th_prev_right = r_pos.copy()
            events.append(GestureEvent(action="transform_start"))
            chips[dom.side] = "TRANSFORM"
            chips[mod.side] = "TRANSFORM"
            return EngineOutput(
                timestamp=timestamp,
                state=self.state,
                mode=self.mode,
                axis_lock=self.axis_lock,
                precision_active=precision_active,
                paused=False,
                dwell_progress=0.0,
                dwell_triggered=False,
                radial_menu_open=self.radial_menu_open,
                radial_menu_pos=self._radial_menu_pos,
                events=events,
                two_hand_visual=TwoHandVisualInfo(
                    active=True,
                    left_pos=(float(l_pos[0]), float(l_pos[1])),
                    right_pos=(float(r_pos[0]), float(r_pos[1])),
                    scale_factor=1.0,
                    roll_deg=0.0,
                    distance=dist,
                    gesture_label="TRANSFORM",
                ),
                active_gesture_chips=chips,
            )

        # Compute deltas with deadband filtering to keep 3D transforms silky-smooth
        raw_dd = dist - self._th_prev_dist
        if abs(raw_dd) < max(0.002, self._cfg.dead_zone):
            raw_dd = 0.0
        d_scale = 1.0 + (raw_dd / max(0.05, self._th_prev_dist)) * gain

        d_angle = angle - self._th_prev_angle
        if d_angle > math.pi:
            d_angle -= 2.0 * math.pi
        elif d_angle < -math.pi:
            d_angle += 2.0 * math.pi
        if abs(d_angle) < 0.008:
            d_angle = 0.0
        d_angle *= gain

        d_mid = (mid - self._th_prev_mid) * gain
        l_move = float(np.linalg.norm(l_pos[:2] - self._th_prev_left[:2]))
        r_move = float(np.linalg.norm(r_pos[:2] - self._th_prev_right[:2]))

        # Orbit with hysteresis: once orbiting, stay orbiting until anchor hand moves significantly
        rx, ry = 0.0, 0.0
        dx = self._apply_deadzone(float(d_mid[0]))
        dy = self._apply_deadzone(float(d_mid[1]))
        dz = self._apply_deadzone(float(d_mid[2]))
        anchor_thr = 0.010 if self._th_orbit_mode else 0.0045
        move_thr = 0.005

        label = "PAN / SCALE"
        if l_move < anchor_thr and r_move > move_thr:
            self._th_orbit_mode = True
            ry = self._apply_deadzone(float(r_pos[0] - self._th_prev_right[0])) * 3.0 * gain
            rx = self._apply_deadzone(float(r_pos[1] - self._th_prev_right[1])) * 3.0 * gain
            dx, dy = 0.0, 0.0
            label = "ORBIT"
        elif r_move < anchor_thr and l_move > move_thr:
            self._th_orbit_mode = True
            ry = self._apply_deadzone(float(l_pos[0] - self._th_prev_left[0])) * 3.0 * gain
            rx = self._apply_deadzone(float(l_pos[1] - self._th_prev_left[1])) * 3.0 * gain
            dx, dy = 0.0, 0.0
            label = "ORBIT"
        else:
            self._th_orbit_mode = False

        dx, dy, dz = self._apply_axis_lock(dx, dy, dz)

        if dx != 0.0 or dy != 0.0 or dz != 0.0 or rx != 0.0 or ry != 0.0 or d_angle != 0.0 or abs(d_scale - 1.0) > 1e-4:
            events.append(
                GestureEvent(
                    action="two_hand_transform",
                    dx=dx,
                    dy=dy,
                    dz=dz,
                    rx=rx,
                    ry=ry,
                    rz=d_angle,
                    scale=d_scale,
                    axis_lock=self.axis_lock,
                    precision=precision_active,
                    label=label,
                )
            )

        self._th_prev_dist = dist
        self._th_prev_angle = angle
        self._th_prev_mid = mid.copy()
        self._th_prev_left = l_pos.copy()
        self._th_prev_right = r_pos.copy()

        total_scale = dist / max(0.02, self._th_init_dist)
        total_roll_deg = math.degrees(angle - self._th_init_angle)
        chips[dom.side] = label
        chips[mod.side] = label

        return EngineOutput(
            timestamp=timestamp,
            state=self.state,
            mode=self.mode,
            axis_lock=self.axis_lock,
            precision_active=precision_active,
            paused=False,
            dwell_progress=0.0,
            dwell_triggered=False,
            radial_menu_open=self.radial_menu_open,
            radial_menu_pos=self._radial_menu_pos,
            events=events,
            two_hand_visual=TwoHandVisualInfo(
                active=True,
                left_pos=(float(l_pos[0]), float(l_pos[1])),
                right_pos=(float(r_pos[0]), float(r_pos[1])),
                scale_factor=total_scale,
                roll_deg=total_roll_deg,
                distance=dist,
                gesture_label=label,
            ),
            active_gesture_chips=chips,
        )
