"""Unit tests for the pure-logic GestureEngine state machine."""

import numpy as np

from airdeck.config import GestureConfig, HandStateConfig
from airdeck.core.gesture_engine import GestureEngine
from airdeck.core.types import AxisLock, FilteredHand, GestureState, HandSide, Mode


def _hand(
    side: HandSide,
    visible: bool = True,
    x: float = 0.5,
    y: float = 0.5,
    z: float = 0.0,
    pinching: bool = False,
    pinch_just_started: bool = False,
    pinch_start_ts: float = 0.0,
    is_fist: bool = False,
    is_index_point: bool = False,
    is_two_fingers: bool = False,
    is_pinky_up_only: bool = False,
    is_open_palm: bool = False,
) -> FilteredHand:
    lm = np.zeros((21, 3), dtype=np.float32)
    lm[8] = [x, y, z]
    return FilteredHand(
        side=side,
        visible=visible,
        confidence=0.95 if visible else 0.0,
        is_held=False,
        landmarks=lm,
        world_landmarks=np.zeros((21, 3), dtype=np.float32),
        velocity=np.zeros(3, dtype=np.float32),
        wrist_pos=np.array([x, y + 0.15, z], dtype=np.float32),
        palm_center=np.array([x, y + 0.05, z], dtype=np.float32),
        index_tip=np.array([x, y, z], dtype=np.float32),
        thumb_tip=np.array([x - 0.02, y, z], dtype=np.float32),
        hand_size=0.18,
        pinch_distance=0.15 if pinching else 0.65,
        pinching=pinching,
        pinch_just_started=pinch_just_started,
        pinch_just_ended=False,
        pinch_start_ts=pinch_start_ts,
        fingers_up=(False, is_index_point, is_two_fingers, False, is_pinky_up_only),
        is_fist=is_fist,
        is_open_palm=is_open_palm,
        is_thumbs_up=False,
        is_index_point=is_index_point,
        is_two_fingers=is_two_fingers,
        is_pinky_up_only=is_pinky_up_only,
        filtered_z=z,
    )


def test_pointing_and_dwell_select():
    eng = GestureEngine(GestureConfig(dwell_time_ms=300.0), HandStateConfig(), Mode.DESKTOP)
    hands = {
        HandSide.LEFT: _hand(HandSide.LEFT, visible=False),
        HandSide.RIGHT: _hand(HandSide.RIGHT, x=0.5, y=0.5, is_index_point=True),
    }
    out1 = eng.tick(hands, 1.0)
    assert out1.state == GestureState.POINTING
    assert any(e.action == "cursor_move" for e in out1.events)

    out2 = eng.tick(hands, 1.35)
    assert out2.dwell_triggered is True
    assert any(e.action == "dwell_select" for e in out2.events)


def test_precision_mode_and_axis_lock_cycle():
    eng = GestureEngine(GestureConfig(gain=1.0, precision_gain=0.15, dead_zone=0.0), HandStateConfig(), Mode.MODELLING_3D)
    # Pinky up rising edge cycles FREE -> X
    h_pinky = {
        HandSide.LEFT: _hand(HandSide.LEFT, is_pinky_up_only=True),
        HandSide.RIGHT: _hand(HandSide.RIGHT, x=0.5, y=0.5, pinching=True, pinch_just_started=True, pinch_start_ts=1.0),
    }
    out = eng.tick(h_pinky, 1.0)
    assert out.axis_lock == AxisLock.X

    # Left fist activates precision mode; move right hand by +0.10 in X and +0.10 in Y
    h_prec = {
        HandSide.LEFT: _hand(HandSide.LEFT, is_fist=True),
        HandSide.RIGHT: _hand(HandSide.RIGHT, x=0.6, y=0.6, pinching=True, pinch_start_ts=1.0),
    }
    out2 = eng.tick(h_prec, 1.05)
    assert out2.precision_active is True
    assert out2.state == GestureState.PRECISION
    move_evs = [e for e in out2.events if e.action == "pinch_move"]
    assert len(move_evs) == 1
    assert move_evs[0].dx > 0.0
    assert move_evs[0].dy == 0.0  # Axis locked to X


def test_two_hand_sync_window_and_global_pause():
    eng = GestureEngine(GestureConfig(pause_hold_ms=500.0), HandStateConfig(two_hand_sync_window_ms=150.0), Mode.MODELLING_3D)

    # Both pinch within 50ms -> TWO_HAND_TRANSFORM
    h_th = {
        HandSide.LEFT: _hand(HandSide.LEFT, x=0.3, y=0.5, pinching=True, pinch_start_ts=1.00),
        HandSide.RIGHT: _hand(HandSide.RIGHT, x=0.7, y=0.5, pinching=True, pinch_start_ts=1.05),
    }
    out = eng.tick(h_th, 1.10)
    assert out.state == GestureState.TWO_HAND_TRANSFORM

    # Both fists held for >500ms -> PAUSED
    h_fists = {
        HandSide.LEFT: _hand(HandSide.LEFT, is_fist=True),
        HandSide.RIGHT: _hand(HandSide.RIGHT, is_fist=True),
    }
    eng.tick(h_fists, 2.00)
    out_p = eng.tick(h_fists, 2.60)
    assert out_p.paused is True
    assert out_p.state == GestureState.PAUSED


def test_cursor_deadzone_and_pre_pinch_lock():
    eng = GestureEngine(GestureConfig(dead_zone=0.01), HandStateConfig(pinch_release_threshold=0.48), Mode.DESKTOP)
    h1 = {
        HandSide.LEFT: _hand(HandSide.LEFT, visible=False),
        HandSide.RIGHT: _hand(HandSide.RIGHT, x=0.50, y=0.50, is_index_point=True),
    }
    out1 = eng.tick(h1, 1.00)
    assert any(e.action == "cursor_move" for e in out1.events)

    # Micro-jitter below dead_zone -> suppressed
    h2 = {
        HandSide.LEFT: _hand(HandSide.LEFT, visible=False),
        HandSide.RIGHT: _hand(HandSide.RIGHT, x=0.502, y=0.502, is_index_point=True),
    }
    out2 = eng.tick(h2, 1.03)
    assert not any(e.action == "cursor_move" for e in out2.events)

    # Pinpoint movement above dead_zone tracks 1:1 with zero elastic slide-back even if pinch_distance is relaxed
    r_fine = _hand(HandSide.RIGHT, x=0.515, y=0.515, is_index_point=True)
    r_fine.pinch_distance = 0.42
    out3 = eng.tick({HandSide.LEFT: _hand(HandSide.LEFT, visible=False), HandSide.RIGHT: r_fine}, 1.06)
    move_evs = [e for e in out3.events if e.action == "cursor_move"]
    assert len(move_evs) == 1
    assert abs(out3.cursor_x - move_evs[0].cursor_x) < 1e-6


def test_single_left_hand_controls_desktop_and_no_radial_trap():
    eng = GestureEngine(GestureConfig(radial_summon_hold_ms=300.0, dead_zone=0.0), HandStateConfig(), Mode.DESKTOP)
    # Only LEFT hand visible with relaxed open palm -> still moves cursor and NEVER traps in radial menu
    l1 = _hand(HandSide.LEFT, x=0.45, y=0.50, is_open_palm=True)
    out1 = eng.tick({HandSide.LEFT: l1, HandSide.RIGHT: _hand(HandSide.RIGHT, visible=False)}, 1.00)
    assert any(e.action == "cursor_move" for e in out1.events)

    out2 = eng.tick({HandSide.LEFT: l1, HandSide.RIGHT: _hand(HandSide.RIGHT, visible=False)}, 1.60)
    assert out2.radial_menu_open is False

    # Quick pinch start -> pinch release emits pinch_click
    l_pinch = _hand(HandSide.LEFT, x=0.45, y=0.50, pinching=True, pinch_just_started=True, pinch_start_ts=1.70)
    out3 = eng.tick({HandSide.LEFT: l_pinch, HandSide.RIGHT: _hand(HandSide.RIGHT, visible=False)}, 1.70)
    assert any(e.action == "pinch_start" for e in out3.events)

    l_rel = _hand(HandSide.LEFT, x=0.45, y=0.50, is_open_palm=True)
    out4 = eng.tick({HandSide.LEFT: l_rel, HandSide.RIGHT: _hand(HandSide.RIGHT, visible=False)}, 1.80)
    assert any(e.action == "pinch_click" for e in out4.events)


def test_swipe_never_triggers_while_clicking_or_pointing():
    eng = GestureEngine(GestureConfig(swipe_velocity_threshold=1.2, dead_zone=0.0), HandStateConfig(), Mode.DESKTOP)
    # 1. Fast movement while pointing (not full open palm) must NOT trigger swipe
    for i in range(4):
        rh = _hand(HandSide.RIGHT, x=0.3 + i * 0.08, y=0.5, is_index_point=True, is_open_palm=True)
        rh.velocity = np.array([2.5, 0.0, 0.0], dtype=np.float32)
        rh.palm_velocity = np.array([2.5, 0.0, 0.0], dtype=np.float32)
        rh.is_full_open_palm = False
        out = eng.tick({HandSide.LEFT: _hand(HandSide.LEFT, visible=False), HandSide.RIGHT: rh}, 1.0 + i * 0.033)
        assert not any(e.action.startswith("swipe_") for e in out.events)

    # 2. Pinch click followed immediately by fast finger opening must NOT trigger swipe (lockout)
    rh_pinch = _hand(HandSide.RIGHT, x=0.5, y=0.5, pinching=True, pinch_just_started=True, pinch_start_ts=2.0)
    eng.tick({HandSide.LEFT: _hand(HandSide.LEFT, visible=False), HandSide.RIGHT: rh_pinch}, 2.0)
    rh_open = _hand(HandSide.RIGHT, x=0.5, y=0.3, is_open_palm=True)
    rh_open.pinch_just_ended = True
    rh_open.is_full_open_palm = True
    rh_open.palm_velocity = np.array([0.0, -3.0, 0.0], dtype=np.float32)
    out_after = eng.tick({HandSide.LEFT: _hand(HandSide.LEFT, visible=False), HandSide.RIGHT: rh_open}, 2.05)
    assert not any(e.action.startswith("swipe_") for e in out_after.events)

    # 3. Deliberate sustained full-open-palm sweep after lockout DOES trigger swipe
    for i in range(3):
        rh_sweep = _hand(HandSide.RIGHT, x=0.3 + i * 0.08, y=0.5, is_open_palm=True)
        rh_sweep.is_full_open_palm = True
        rh_sweep.palm_center = np.array([0.3 + i * 0.08, 0.55, 0.0], dtype=np.float32)
        rh_sweep.palm_velocity = np.array([2.2, 0.0, 0.0], dtype=np.float32)
        out_sw = eng.tick({HandSide.LEFT: _hand(HandSide.LEFT, visible=False), HandSide.RIGHT: rh_sweep}, 3.0 + i * 0.033)
    assert any(e.action == "swipe_right" for e in out_sw.events)


def test_relative_precision_pointer_and_pre_pinch_lock():
    eng = GestureEngine(GestureConfig(precision_gain=0.15, dead_zone=0.002), HandStateConfig(), Mode.DESKTOP)
    # Start pointing at x=0.5
    rh0 = _hand(HandSide.RIGHT, x=0.50, y=0.50, is_index_point=True)
    eng.tick({HandSide.LEFT: _hand(HandSide.LEFT, visible=False), HandSide.RIGHT: rh0}, 1.0)

    # Engage left-fist precision mode and move right hand +0.20 in X (in active region 0.68 wide -> +0.294 * 0.15 = +0.0441)
    lh_fist = _hand(HandSide.LEFT, is_fist=True)
    rh1 = _hand(HandSide.RIGHT, x=0.70, y=0.50, is_index_point=True)
    out1 = eng.tick({HandSide.LEFT: lh_fist, HandSide.RIGHT: rh1}, 1.033)
    assert out1.precision_active is True
    assert abs(out1.cursor_x - (0.5 + (0.20 / 0.68) * 0.15)) < 0.005

    # Next frame hand stops at 0.70 -> cursor must NOT creep further
    out2 = eng.tick({HandSide.LEFT: lh_fist, HandSide.RIGHT: rh1}, 1.066)
    assert abs(out2.cursor_x - out1.cursor_x) < 1e-6

    # Pre-pinching freezes cursor position so finger closure doesn't drift off target
    rh_pre = _hand(HandSide.RIGHT, x=0.75, y=0.55, is_index_point=True)
    rh_pre.pre_pinching = True
    out3 = eng.tick({HandSide.LEFT: _hand(HandSide.LEFT, visible=False), HandSide.RIGHT: rh_pre}, 1.10)
    assert abs(out3.cursor_x - out2.cursor_x) < 1e-6
