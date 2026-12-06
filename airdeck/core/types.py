"""Shared data types and enums for the AirDeck core pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple
import numpy as np


class HandSide(str, Enum):
    LEFT = "left"
    RIGHT = "right"


class Mode(str, Enum):
    DESKTOP = "desktop"
    MODELLING_3D = "3d_modelling"
    PRESENTATION = "presentation"
    MEDIA = "media"


class GestureState(str, Enum):
    IDLE = "IDLE"
    POINTING = "POINTING"
    PINCHING = "PINCHING"
    SCROLLING = "SCROLLING"
    TWO_HAND_TRANSFORM = "TWO_HAND_TRANSFORM"
    PRECISION = "PRECISION"
    LOCKED = "LOCKED"
    PAUSED = "PAUSED"


class AxisLock(str, Enum):
    FREE = "FREE"
    X = "X"
    Y = "Y"
    Z = "Z"


# Standard MediaPipe 21-landmark indices
WRIST = 0
THUMB_CMC = 1
THUMB_MCP = 2
THUMB_IP = 3
THUMB_TIP = 4
INDEX_MCP = 5
INDEX_PIP = 6
INDEX_DIP = 7
INDEX_TIP = 8
MIDDLE_MCP = 9
MIDDLE_PIP = 10
MIDDLE_DIP = 11
MIDDLE_TIP = 12
RING_MCP = 13
RING_PIP = 14
RING_DIP = 15
RING_TIP = 16
PINKY_MCP = 17
PINKY_PIP = 18
PINKY_DIP = 19
PINKY_TIP = 20

HAND_CONNECTIONS: Tuple[Tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17),
)


@dataclass
class RawHandDetection:
    """Raw single-hand detection from the tracker backend."""
    landmarks: np.ndarray          # shape (21, 3), normalized image coords [0..1]
    world_landmarks: np.ndarray    # shape (21, 3), metric meters
    handedness_label: str          # "Left" or "Right" from backend
    score: float                   # confidence [0..1]


@dataclass
class FilteredHand:
    """Tracked, identity-stable, filtered hand state."""
    side: HandSide
    visible: bool
    confidence: float
    is_held: bool                  # True during <=200ms dropout hold
    landmarks: np.ndarray          # shape (21, 3), filtered
    world_landmarks: np.ndarray    # shape (21, 3)
    velocity: np.ndarray           # shape (3,) index tip velocity (norm units/s)
    wrist_pos: np.ndarray          # shape (3,)
    palm_center: np.ndarray        # shape (3,)
    index_tip: np.ndarray          # shape (3,)
    thumb_tip: np.ndarray          # shape (3,)
    hand_size: float               # wrist to middle MCP distance
    pinch_distance: float          # normalized by hand_size
    pinching: bool
    pinch_just_started: bool
    pinch_just_ended: bool
    pinch_start_ts: float
    fingers_up: Tuple[bool, bool, bool, bool, bool]  # thumb, index, middle, ring, pinky
    is_fist: bool
    is_open_palm: bool
    is_thumbs_up: bool
    is_index_point: bool
    is_two_fingers: bool
    is_pinky_up_only: bool
    filtered_z: float              # Kalman-filtered relative depth
    cursor_anchor: Optional[np.ndarray] = None  # Stabilized cursor point (index MCP/tip blend)
    right_pinch_just_started: bool = False      # Thumb + middle quick pinch for right-click
    palm_velocity: Optional[np.ndarray] = None  # shape (3,) palm/wrist velocity (norm units/s)
    is_full_open_palm: bool = False             # All 4 fingers clearly extended (for intentional swipes)
    pre_pinching: bool = False                  # True while fingers are in debounce/closing transition


@dataclass
class GestureEvent:
    """Discrete or continuous action emitted by the GestureEngine."""
    action: str                    # e.g. "cursor_move", "left_click", "transform", "scroll", "swipe_left"
    dx: float = 0.0
    dy: float = 0.0
    dz: float = 0.0
    rx: float = 0.0
    ry: float = 0.0
    rz: float = 0.0
    scale: float = 1.0
    cursor_x: float = 0.5          # mapped normalized screen x [0..1]
    cursor_y: float = 0.5          # mapped normalized screen y [0..1]
    scroll_delta: float = 0.0
    value: float = 0.0
    axis_lock: AxisLock = AxisLock.FREE
    precision: bool = False
    label: str = ""


@dataclass
class TwoHandVisualInfo:
    """Visual metadata for two-hand HUD bridge."""
    active: bool = False
    left_pos: Tuple[float, float] = (0.0, 0.0)
    right_pos: Tuple[float, float] = (0.0, 0.0)
    scale_factor: float = 1.0
    roll_deg: float = 0.0
    distance: float = 0.0
    gesture_label: str = ""


@dataclass
class EngineOutput:
    """Complete output of a single GestureEngine tick."""
    timestamp: float
    state: GestureState
    mode: Mode
    axis_lock: AxisLock
    precision_active: bool
    paused: bool
    dwell_progress: float          # 0.0 to 1.0
    dwell_triggered: bool
    radial_menu_open: bool
    radial_menu_pos: Tuple[float, float] = (0.5, 0.5)
    cursor_x: float = 0.5
    cursor_y: float = 0.5
    radial_summon_progress: float = 0.0
    pause_hold_progress: float = 0.0
    events: List[GestureEvent] = field(default_factory=list)
    two_hand_visual: TwoHandVisualInfo = field(default_factory=TwoHandVisualInfo)
    active_gesture_chips: Dict[HandSide, str] = field(default_factory=dict)


@dataclass
class PerfMetrics:
    """Live system & pipeline performance metrics."""
    camera_fps: float = 0.0
    inference_fps: float = 0.0
    pipeline_fps: float = 0.0
    latency_ms: float = 0.0
    inference_ms: float = 0.0
    cpu_percent: float = 0.0
    ram_mb: float = 0.0
    skipped_frames: int = 0
    low_light: bool = False
    camera_connected: bool = False
    auto_paused: bool = False
    effects_tier: str = "high"
