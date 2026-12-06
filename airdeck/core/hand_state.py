"""Two-hand tracking with mirrored handedness correction, crossing-safe wrist matching, dropout hold, and pinch hysteresis."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from airdeck.config import FilterConfig, HandStateConfig
from airdeck.core.filters import DepthKalmanFilter, VectorizedOneEuroFilter
from airdeck.core.types import (
    INDEX_DIP,
    INDEX_MCP,
    INDEX_PIP,
    INDEX_TIP,
    MIDDLE_MCP,
    MIDDLE_PIP,
    MIDDLE_TIP,
    PINKY_MCP,
    PINKY_PIP,
    PINKY_TIP,
    RING_MCP,
    RING_PIP,
    RING_TIP,
    THUMB_IP,
    THUMB_MCP,
    THUMB_TIP,
    WRIST,
    FilteredHand,
    HandSide,
    RawHandDetection,
)


def _dist2d(a: np.ndarray, b: np.ndarray) -> float:
    return float(math.hypot(float(a[0] - b[0]), float(a[1] - b[1])))


def _dist3d(a: np.ndarray, b: np.ndarray) -> float:
    dx = float(a[0] - b[0])
    dy = float(a[1] - b[1])
    dz = float(a[2] - b[2])
    return math.sqrt(dx * dx + dy * dy + dz * dz)


def _compute_hand_size(lm: np.ndarray) -> float:
    return max(0.03, _dist2d(lm[WRIST], lm[MIDDLE_MCP]))


def _compute_fingers_up(lm: np.ndarray, hand_size: float) -> Tuple[bool, bool, bool, bool, bool]:
    """Orientation-robust 3D finger extension check tolerant of relaxed hand tilt."""
    wrist = lm[WRIST]
    thumb_up = _dist3d(lm[THUMB_TIP], lm[PINKY_MCP]) > _dist3d(lm[THUMB_IP], lm[PINKY_MCP]) * 1.08 and (
        _dist3d(lm[THUMB_TIP], lm[INDEX_MCP]) > hand_size * 0.38
    )

    def _finger_ext(tip_idx: int, pip_idx: int, mcp_idx: int) -> bool:
        d_tip = _dist3d(lm[tip_idx], wrist)
        d_pip = _dist3d(lm[pip_idx], wrist)
        d_mcp = _dist3d(lm[mcp_idx], wrist)
        return d_tip > d_pip * 1.02 and d_tip > d_mcp * 1.12

    index_up = _finger_ext(INDEX_TIP, INDEX_PIP, INDEX_MCP)
    middle_up = _finger_ext(MIDDLE_TIP, MIDDLE_PIP, MIDDLE_MCP)
    ring_up = _finger_ext(RING_TIP, RING_PIP, RING_MCP)
    pinky_up = _finger_ext(PINKY_TIP, PINKY_PIP, PINKY_MCP)
    return (thumb_up, index_up, middle_up, ring_up, pinky_up)


class SingleHandTracker:
    """Maintains filter, pinch hysteresis/debounce, and 200ms dropout hold for one hand."""

    def __init__(
        self,
        side: HandSide,
        filter_cfg: FilterConfig,
        hs_cfg: HandStateConfig,
        baseline_hand_size: float = 0.18,
    ) -> None:
        self.side = side
        self._filter_cfg = filter_cfg
        self._hs_cfg = hs_cfg
        self._baseline_hand_size = max(0.05, baseline_hand_size)

        self._lm_filter = VectorizedOneEuroFilter(
            shape=(21, 3),
            min_cutoff=filter_cfg.min_cutoff,
            beta=filter_cfg.beta,
            d_cutoff=filter_cfg.d_cutoff,
        )
        self._depth_filter = DepthKalmanFilter(
            process_noise=filter_cfg.depth_kalman_process_noise,
            measurement_noise=filter_cfg.depth_kalman_measurement_noise,
        )

        self._last_seen_ts: float = -1.0
        self._last_lm: Optional[np.ndarray] = None
        self._last_world: Optional[np.ndarray] = None
        self._last_score: float = 0.0
        self._was_lost: bool = True

        # Pinch state with hysteresis + debounce
        self._pinching: bool = False
        self._pinch_start_ts: float = 0.0
        self._pinch_candidate_frames: int = 0
        self._release_candidate_frames: int = 0
        self._right_pinching: bool = False
        self._rpinch_candidate_frames: int = 0

    def update_configs(
        self,
        filter_cfg: FilterConfig,
        hs_cfg: HandStateConfig,
        baseline_hand_size: Optional[float] = None,
    ) -> None:
        self._filter_cfg = filter_cfg
        self._hs_cfg = hs_cfg
        if baseline_hand_size is not None:
            self._baseline_hand_size = max(0.05, baseline_hand_size)
        self._lm_filter.update_params(filter_cfg.min_cutoff, filter_cfg.beta, filter_cfg.d_cutoff)
        self._depth_filter.q = filter_cfg.depth_kalman_process_noise
        self._depth_filter.r = filter_cfg.depth_kalman_measurement_noise

    def reset(self) -> None:
        self._lm_filter.reset()
        self._depth_filter.reset()
        self._last_seen_ts = -1.0
        self._last_lm = None
        self._last_world = None
        self._was_lost = True
        self._pinching = False
        self._pinch_candidate_frames = 0
        self._release_candidate_frames = 0
        self._right_pinching = False
        self._rpinch_candidate_frames = 0

    @property
    def last_wrist(self) -> Optional[np.ndarray]:
        if self._last_lm is None:
            return None
        return self._last_lm[WRIST]

    def is_recently_active(self, timestamp: float) -> bool:
        if self._last_seen_ts < 0.0:
            return False
        return (timestamp - self._last_seen_ts) * 1000.0 <= self._hs_cfg.dropout_hold_ms

    def update(self, detection: Optional[RawHandDetection], timestamp: float) -> FilteredHand:
        prev_pinching = self._pinching

        if detection is not None:
            # Smooth re-sync if returning from full loss
            if self._was_lost:
                self._lm_filter.reset()
                self._depth_filter.reset()
                self._was_lost = False

            filtered_lm = self._lm_filter.filter(detection.landmarks, timestamp)
            self._last_lm = filtered_lm
            self._last_world = detection.world_landmarks
            self._last_score = detection.score
            self._last_seen_ts = timestamp
            is_held = False
            visible = True
        else:
            # Dropout / occlusion check
            dt_ms = (timestamp - self._last_seen_ts) * 1000.0 if self._last_seen_ts >= 0.0 else 1e9
            if self._last_lm is not None and dt_ms <= self._hs_cfg.dropout_hold_ms:
                # Hold last known state during brief occlusion; never release a grab instantly
                filtered_lm = self._last_lm
                is_held = True
                visible = True
            else:
                self._was_lost = True
                self._pinching = False
                self._pinch_candidate_frames = 0
                self._release_candidate_frames = 0
                return self._empty_hand()

        world_lm = self._last_world if self._last_world is not None else np.zeros((21, 3), dtype=np.float32)
        hand_size = _compute_hand_size(filtered_lm)
        fingers_up = _compute_fingers_up(filtered_lm, hand_size)
        thumb_up, index_up, middle_up, ring_up, pinky_up = fingers_up

        # Use raw detection landmarks for pinch distance so One-Euro filter lag never swallows fast clicks
        ref_lm = detection.landmarks if detection is not None else filtered_lm
        raw_hs = _compute_hand_size(ref_lm)
        pinch_dist = _dist2d(ref_lm[THUMB_TIP], ref_lm[INDEX_TIP]) / raw_hs
        mid_pinch_dist = _dist2d(ref_lm[THUMB_TIP], ref_lm[MIDDLE_TIP]) / raw_hs

        # 3D world-landmark pinch validation (prevents perspective foreshortening false clicks when hand tilts)
        pinch_3d_ok = True
        mid_pinch_3d_ok = True
        if detection is not None and np.any(world_lm != 0.0):
            whs = _dist3d(world_lm[WRIST], world_lm[MIDDLE_MCP])
            if whs > 0.02:
                p3d = _dist3d(world_lm[THUMB_TIP], world_lm[INDEX_TIP]) / whs
                mp3d = _dist3d(world_lm[THUMB_TIP], world_lm[MIDDLE_TIP]) / whs
                pinch_3d_ok = p3d <= self._hs_cfg.pinch_close_threshold * 1.45
                mid_pinch_3d_ok = mp3d <= self._hs_cfg.pinch_close_threshold * 1.35

        # Reject slight closing / curling into a fist as a pinch click (only when full PIP landmarks exist).
        # Evaluate on raw ref_lm so One-Euro filter lag never desyncs finger curl from raw pinch_dist.
        has_full_landmarks = bool(np.any(ref_lm[INDEX_PIP] != 0.0) and np.any(ref_lm[MIDDLE_PIP] != 0.0))
        if has_full_landmarks and detection is not None:
            raw_fingers_up = _compute_fingers_up(ref_lm, raw_hs)
            closing_into_fist = (
                (not raw_fingers_up[1])
                and (not raw_fingers_up[2])
                and (not raw_fingers_up[3])
                and (not raw_fingers_up[4])
            )
        else:
            closing_into_fist = has_full_landmarks and (
                (not index_up) and (not middle_up) and (not ring_up) and (not pinky_up)
            )
        # Ensure thumb is reaching toward index tip, not resting near index knuckle while hand closes
        curled_thumb_false_pinch = False
        if has_full_landmarks and not self._pinching:
            d_tip = _dist2d(ref_lm[THUMB_TIP], ref_lm[INDEX_TIP])
            d_mcp = _dist2d(ref_lm[THUMB_TIP], ref_lm[INDEX_MCP])
            if d_mcp < d_tip * 0.92:
                curled_thumb_false_pinch = True

        # Pinch hysteresis + debounce (only update on fresh detections; freeze on hold)
        if not is_held:
            debounce = max(1, self._hs_cfg.pinch_debounce_frames)
            if not self._pinching:
                can_start_pinch = (
                    pinch_3d_ok
                    and (not closing_into_fist)
                    and (not curled_thumb_false_pinch)
                )
                if can_start_pinch and pinch_dist < self._hs_cfg.pinch_close_threshold * 0.50:
                    # Clear firm tip-to-tip contact: immediate responsive click
                    self._pinching = True
                    self._pinch_start_ts = timestamp
                    self._pinch_candidate_frames = 0
                elif can_start_pinch and pinch_dist < self._hs_cfg.pinch_close_threshold:
                    self._pinch_candidate_frames += 1
                    if self._pinch_candidate_frames >= debounce:
                        self._pinching = True
                        self._pinch_start_ts = timestamp
                        self._pinch_candidate_frames = 0
                else:
                    self._pinch_candidate_frames = 0
            else:
                if pinch_dist > self._hs_cfg.pinch_release_threshold:
                    self._release_candidate_frames += 1
                    if self._release_candidate_frames >= debounce:
                        self._pinching = False
                        self._release_candidate_frames = 0
                else:
                    self._release_candidate_frames = 0

        pinch_just_started = self._pinching and not prev_pinching
        pinch_just_ended = (not self._pinching) and prev_pinching
        pre_pinching = (
            (not self._pinching)
            and (not closing_into_fist)
            and (not curled_thumb_false_pinch)
            and pinch_3d_ok
            and (pinch_dist < self._hs_cfg.pinch_close_threshold * 1.15)
        )

        # Depth Z: combine world Z with apparent hand-size change, filtered by Kalman
        raw_z = float(world_lm[WRIST, 2]) - (hand_size - self._baseline_hand_size) * 1.4
        filtered_z = self._depth_filter.update(raw_z, timestamp)

        is_fist = (not index_up) and (not middle_up) and (not ring_up) and (not pinky_up)
        is_open_palm = index_up and middle_up and ring_up and (thumb_up or pinky_up)
        is_full_open_palm = index_up and middle_up and ring_up and pinky_up
        is_thumbs_up = thumb_up and (not index_up) and (not middle_up) and (not ring_up) and (not pinky_up)
        # Relaxed pointing: tolerates loosely half-open ring or pinky
        is_index_point = index_up and (not middle_up) and (not (ring_up and pinky_up)) and (not self._pinching)
        # Clear two-finger V-sign scroll: requires ring and pinky down so relaxed pointing never triggers scroll
        is_two_fingers = index_up and middle_up and (not ring_up) and (not pinky_up) and (not self._pinching)
        is_pinky_up_only = pinky_up and (not index_up) and (not middle_up) and (not ring_up)

        # Thumb + middle quick pinch for right-click (only when index is clearly up & not left-pinching)
        prev_rpinch = self._right_pinching
        if (
            not is_held
            and index_up
            and (not self._pinching)
            and pinch_dist > self._hs_cfg.pinch_release_threshold
        ):
            r_debounce = max(2, self._hs_cfg.pinch_debounce_frames)
            if (
                not self._right_pinching
                and mid_pinch_3d_ok
                and mid_pinch_dist < self._hs_cfg.pinch_close_threshold * 0.90
            ):
                self._rpinch_candidate_frames += 1
                if self._rpinch_candidate_frames >= r_debounce:
                    self._right_pinching = True
                    self._rpinch_candidate_frames = 0
            elif self._right_pinching and mid_pinch_dist > self._hs_cfg.pinch_release_threshold:
                self._right_pinching = False
                self._rpinch_candidate_frames = 0
            else:
                self._rpinch_candidate_frames = 0
        else:
            self._right_pinching = False
            self._rpinch_candidate_frames = 0
        right_pinch_just_started = self._right_pinching and (not prev_rpinch)

        palm_center = (
            0.25 * filtered_lm[WRIST]
            + 0.25 * filtered_lm[INDEX_MCP]
            + 0.30 * filtered_lm[MIDDLE_MCP]
            + 0.20 * filtered_lm[PINKY_MCP]
        ).astype(np.float32)
        cursor_anchor = filtered_lm[INDEX_TIP].copy()
        vel_tip = self._lm_filter.velocity[INDEX_TIP]
        vel_palm = self._lm_filter.velocity[MIDDLE_MCP].copy()

        return FilteredHand(
            side=self.side,
            visible=visible,
            confidence=self._last_score if not is_held else self._last_score * 0.7,
            is_held=is_held,
            landmarks=filtered_lm,
            world_landmarks=world_lm,
            velocity=vel_tip,
            wrist_pos=filtered_lm[WRIST].copy(),
            palm_center=palm_center.astype(np.float32),
            index_tip=filtered_lm[INDEX_TIP].copy(),
            thumb_tip=filtered_lm[THUMB_TIP].copy(),
            hand_size=hand_size,
            pinch_distance=pinch_dist,
            pinching=self._pinching,
            pinch_just_started=pinch_just_started,
            pinch_just_ended=pinch_just_ended,
            pinch_start_ts=self._pinch_start_ts,
            fingers_up=fingers_up,
            is_fist=is_fist,
            is_open_palm=is_open_palm,
            is_thumbs_up=is_thumbs_up,
            is_index_point=is_index_point,
            is_two_fingers=is_two_fingers,
            is_pinky_up_only=is_pinky_up_only,
            filtered_z=filtered_z,
            cursor_anchor=cursor_anchor,
            right_pinch_just_started=right_pinch_just_started,
            palm_velocity=vel_palm,
            is_full_open_palm=is_full_open_palm,
            pre_pinching=pre_pinching,
        )

    def predict_index_tip(self, timestamp: float) -> Optional[np.ndarray]:
        """Predict index fingertip at HUD render time for sub-frame 60 FPS smoothness."""
        if not self._filter_cfg.enable_prediction or self._was_lost:
            return None
        pred = self._lm_filter.predict(timestamp)
        if pred is None:
            return None
        return pred[INDEX_TIP].astype(np.float32)

    def _empty_hand(self) -> FilteredHand:
        z3 = np.zeros(3, dtype=np.float32)
        return FilteredHand(
            side=self.side,
            visible=False,
            confidence=0.0,
            is_held=False,
            landmarks=np.zeros((21, 3), dtype=np.float32),
            world_landmarks=np.zeros((21, 3), dtype=np.float32),
            velocity=z3,
            wrist_pos=z3,
            palm_center=z3,
            index_tip=z3,
            thumb_tip=z3,
            hand_size=self._baseline_hand_size,
            pinch_distance=1.0,
            pinching=False,
            pinch_just_started=False,
            pinch_just_ended=False,
            pinch_start_ts=0.0,
            fingers_up=(False, False, False, False, False),
            is_fist=False,
            is_open_palm=False,
            is_thumbs_up=False,
            is_index_point=False,
            is_two_fingers=False,
            is_pinky_up_only=False,
            filtered_z=0.0,
        )


class TwoHandTracker:
    """Assigns detections to LEFT and RIGHT trackers stably across mirror flips and hand crossings."""

    def __init__(
        self,
        filter_cfg: FilterConfig,
        hs_cfg: HandStateConfig,
        mirror: bool = True,
        baseline_hand_size: float = 0.18,
    ) -> None:
        self._mirror = mirror
        self._hs_cfg = hs_cfg
        self.trackers: Dict[HandSide, SingleHandTracker] = {
            HandSide.LEFT: SingleHandTracker(HandSide.LEFT, filter_cfg, hs_cfg, baseline_hand_size),
            HandSide.RIGHT: SingleHandTracker(HandSide.RIGHT, filter_cfg, hs_cfg, baseline_hand_size),
        }

    def update_configs(
        self,
        filter_cfg: FilterConfig,
        hs_cfg: HandStateConfig,
        mirror: bool,
        baseline_hand_size: Optional[float] = None,
    ) -> None:
        self._mirror = mirror
        self._hs_cfg = hs_cfg
        for tr in self.trackers.values():
            tr.update_configs(filter_cfg, hs_cfg, baseline_hand_size)

    def _corrected_side(self, label: str) -> HandSide:
        is_right = label.lower().startswith("r")
        if self._mirror:
            is_right = not is_right
        return HandSide.RIGHT if is_right else HandSide.LEFT

    def update(self, detections: List[RawHandDetection], timestamp: float) -> Dict[HandSide, FilteredHand]:
        assigned: Dict[HandSide, Optional[RawHandDetection]] = {
            HandSide.LEFT: None,
            HandSide.RIGHT: None,
        }

        if len(detections) == 1:
            det = detections[0]
            wrist = det.landmarks[WRIST]
            # Match by nearest active wrist if only one hand was recently active
            best_side: Optional[HandSide] = None
            best_d = self._hs_cfg.crossing_match_max_dist
            for side, tr in self.trackers.items():
                if tr.is_recently_active(timestamp) and tr.last_wrist is not None:
                    d = _dist2d(wrist, tr.last_wrist)
                    if d < best_d:
                        best_d = d
                        best_side = side
            if best_side is None:
                best_side = self._corrected_side(det.handedness_label)
            assigned[best_side] = det

        elif len(detections) >= 2:
            d0, d1 = detections[0], detections[1]
            w0, w1 = d0.landmarks[WRIST], d1.landmarks[WRIST]
            lw = self.trackers[HandSide.LEFT].last_wrist
            rw = self.trackers[HandSide.RIGHT].last_wrist

            left_active = self.trackers[HandSide.LEFT].is_recently_active(timestamp) and lw is not None
            right_active = self.trackers[HandSide.RIGHT].is_recently_active(timestamp) and rw is not None

            if left_active and right_active:
                # Optimal 2x2 assignment by minimum total wrist displacement (survives crossings)
                cost_a = _dist2d(w0, lw) + _dist2d(w1, rw)
                cost_b = _dist2d(w1, lw) + _dist2d(w0, rw)
                if cost_a <= cost_b:
                    assigned[HandSide.LEFT] = d0
                    assigned[HandSide.RIGHT] = d1
                else:
                    assigned[HandSide.LEFT] = d1
                    assigned[HandSide.RIGHT] = d0
            else:
                s0 = self._corrected_side(d0.handedness_label)
                s1 = self._corrected_side(d1.handedness_label)
                if s0 != s1:
                    assigned[s0] = d0
                    assigned[s1] = d1
                else:
                    # Fallback: leftmost wrist in image is user's left hand when mirrored
                    if w0[0] <= w1[0]:
                        assigned[HandSide.LEFT] = d0
                        assigned[HandSide.RIGHT] = d1
                    else:
                        assigned[HandSide.LEFT] = d1
                        assigned[HandSide.RIGHT] = d0

        return {
            HandSide.LEFT: self.trackers[HandSide.LEFT].update(assigned[HandSide.LEFT], timestamp),
            HandSide.RIGHT: self.trackers[HandSide.RIGHT].update(assigned[HandSide.RIGHT], timestamp),
        }
