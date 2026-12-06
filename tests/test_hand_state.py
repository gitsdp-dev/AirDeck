"""Unit tests for TwoHandTracker: mirror fix, crossing stability, dropout hold, pinch hysteresis."""

import numpy as np

from airdeck.config import FilterConfig, HandStateConfig
from airdeck.core.hand_state import TwoHandTracker
from airdeck.core.types import HandSide, RawHandDetection


def _make_hand_lm(cx: float, cy: float, pinch_dist: float = 0.08) -> np.ndarray:
    lm = np.zeros((21, 3), dtype=np.float32)
    lm[0] = [cx, cy + 0.18, 0.0]  # wrist
    lm[9] = [cx, cy, 0.0]         # middle MCP -> hand_size = 0.18
    lm[5] = [cx - 0.03, cy, 0.0]
    lm[17] = [cx + 0.04, cy, 0.0]
    lm[8] = [cx - 0.02, cy - 0.10, 0.0]  # index tip
    lm[4] = [cx - 0.02 - pinch_dist, cy - 0.10, 0.0]  # thumb tip
    return lm


def test_mirrored_handedness_and_crossing_identity():
    tracker = TwoHandTracker(FilterConfig(), HandStateConfig(), mirror=True)
    # Mirrored: MediaPipe "Left" at x=0.7 is user's RIGHT hand
    det_r = RawHandDetection(_make_hand_lm(0.70, 0.50), np.zeros((21, 3), np.float32), "Left", 0.95)
    det_l = RawHandDetection(_make_hand_lm(0.30, 0.50), np.zeros((21, 3), np.float32), "Right", 0.95)
    res = tracker.update([det_r, det_l], 1.00)
    assert res[HandSide.RIGHT].visible
    assert res[HandSide.LEFT].visible
    assert res[HandSide.RIGHT].wrist_pos[0] > 0.6

    # Frame 2: MediaPipe accidentally flips labels during crossing, but wrists are still near 0.70 & 0.30
    det_r_flip = RawHandDetection(_make_hand_lm(0.69, 0.50), np.zeros((21, 3), np.float32), "Right", 0.90)
    det_l_flip = RawHandDetection(_make_hand_lm(0.31, 0.50), np.zeros((21, 3), np.float32), "Left", 0.90)
    res2 = tracker.update([det_r_flip, det_l_flip], 1.033)
    assert res2[HandSide.RIGHT].wrist_pos[0] > 0.6
    assert res2[HandSide.LEFT].wrist_pos[0] < 0.4


def test_dropout_hold_and_pinch_hysteresis():
    hs_cfg = HandStateConfig(
        dropout_hold_ms=200.0,
        pinch_close_threshold=0.25,
        pinch_release_threshold=0.40,
        pinch_debounce_frames=3,
    )
    tracker = TwoHandTracker(FilterConfig(), hs_cfg, mirror=True)

    # 3 frames of closed pinch (dist 0.02 / 0.18 = 0.11 < 0.25)
    for i in range(3):
        det = RawHandDetection(_make_hand_lm(0.7, 0.5, pinch_dist=0.02), np.zeros((21, 3), np.float32), "Left", 0.95)
        res = tracker.update([det], 1.0 + i * 0.033)
    assert res[HandSide.RIGHT].pinching is True

    # Brief 100ms dropout -> should hold pinching state
    res_hold = tracker.update([], 1.166)
    assert res_hold[HandSide.RIGHT].visible is True
    assert res_hold[HandSide.RIGHT].is_held is True
    assert res_hold[HandSide.RIGHT].pinching is True

    # >200ms dropout -> hand declared lost
    res_lost = tracker.update([], 1.350)
    assert res_lost[HandSide.RIGHT].visible is False
    assert res_lost[HandSide.RIGHT].pinching is False


def _make_full_hand(cx: float, cy: float, pinch_dist: float = 0.08, fist: bool = False) -> np.ndarray:
    lm = np.zeros((21, 3), dtype=np.float32)
    lm[0] = [cx, cy + 0.18, 0.0]  # wrist
    # Finger bases (MCP), PIPs, DIPs, TIPs
    offsets = [(-0.04, 1), (-0.01, 5), (0.02, 9), (0.05, 13), (0.08, 17)]
    for idx_f, (xo, base) in enumerate(offsets):
        if idx_f == 0:
            lm[1] = [cx - 0.04, cy + 0.12, 0.0]
            lm[2] = [cx - 0.06, cy + 0.07, 0.0]
            lm[3] = [cx - 0.06, cy + 0.03, 0.0]
            continue
        lm[base] = [cx + xo, cy, 0.0]
        if fist:
            lm[base + 1] = [cx + xo, cy + 0.04, 0.0]
            lm[base + 2] = [cx + xo, cy + 0.08, 0.0]
            lm[base + 3] = [cx + xo, cy + 0.11, 0.0]
        else:
            lm[base + 1] = [cx + xo, cy - 0.05, 0.0]
            lm[base + 2] = [cx + xo, cy - 0.09, 0.0]
            lm[base + 3] = [cx + xo, cy - 0.12, 0.0]
    if fist:
        lm[4] = [cx - 0.01, cy + 0.09, 0.0]
    else:
        lm[4] = [lm[8, 0] - pinch_dist, lm[8, 1], 0.0]
    return lm


def test_slight_closing_fist_and_tilted_hand_do_not_click():
    tracker = TwoHandTracker(FilterConfig(), HandStateConfig(), mirror=True)
    # 1. Slight closing (pinch_dist=0.055 -> 0.055/0.18 = 0.305 > 0.24 default) must NOT pinch
    for i in range(4):
        lm = _make_full_hand(0.7, 0.5, pinch_dist=0.055, fist=False)
        res = tracker.update([RawHandDetection(lm, lm * 0.5, "Left", 0.95)], 1.0 + i * 0.033)
        assert res[HandSide.RIGHT].pinching is False

    # 2. Full fist (even if thumb & index sit close in 2D) must NOT trigger a click
    for i in range(4):
        lm_fist = _make_full_hand(0.7, 0.5, fist=True)
        res = tracker.update([RawHandDetection(lm_fist, lm_fist * 0.5, "Left", 0.95)], 1.2 + i * 0.033)
        assert res[HandSide.RIGHT].pinching is False

    # 3. 2D foreshortened overlap while 3D world landmarks are far apart must NOT pinch
    lm_2d = _make_full_hand(0.7, 0.5, pinch_dist=0.01, fist=False)
    lm_3d = _make_full_hand(0.7, 0.5, pinch_dist=0.10, fist=False) * 0.5
    for i in range(4):
        res = tracker.update([RawHandDetection(lm_2d, lm_3d, "Left", 0.95)], 1.5 + i * 0.033)
        assert res[HandSide.RIGHT].pinching is False

    # 4. Genuine 2D + 3D firm pinch DOES trigger after debounce
    lm_ok = _make_full_hand(0.7, 0.5, pinch_dist=0.025, fist=False)
    for i in range(3):
        res = tracker.update([RawHandDetection(lm_ok, lm_ok * 0.5, "Left", 0.95)], 1.8 + i * 0.033)
    assert res[HandSide.RIGHT].pinching is True
