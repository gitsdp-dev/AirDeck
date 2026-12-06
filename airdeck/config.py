"""Configuration management for AirDeck using dataclasses and JSON persistence."""

from __future__ import annotations

import json
import logging
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict

logger = logging.getLogger(__name__)

PACKAGE_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = PACKAGE_DIR / "default_config.json"


def get_user_config_dir() -> Path:
    """Return the per-user configuration directory."""
    if os.name == "nt":
        base = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming"))
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
    cfg_dir = base / "AirDeck"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    return cfg_dir


@dataclass
class CameraConfig:
    device_index: int = 0
    backend: str = "dshow"  # "dshow" (default on Windows) or "msmf"
    width: int = 640
    height: int = 480
    fps: int = 30
    mirror: bool = True
    use_mjpg: bool = True
    low_light_luma_threshold: float = 24.0


@dataclass
class TrackerConfig:
    backend: str = "mediapipe_cpu"
    max_num_hands: int = 2
    model_complexity: int = 0
    min_detection_confidence: float = 0.6
    min_tracking_confidence: float = 0.5
    frame_budget_ms: float = 36.0
    adaptive_skip: bool = True


@dataclass
class FilterConfig:
    min_cutoff: float = 1.0
    beta: float = 0.055
    d_cutoff: float = 1.0
    depth_kalman_process_noise: float = 0.004
    depth_kalman_measurement_noise: float = 0.04
    enable_prediction: bool = True


@dataclass
class HandStateConfig:
    dominant_hand: str = "right"
    dropout_hold_ms: float = 200.0
    pinch_close_threshold: float = 0.24
    pinch_release_threshold: float = 0.36
    pinch_debounce_frames: int = 2
    two_hand_sync_window_ms: float = 150.0
    crossing_match_max_dist: float = 0.35


@dataclass
class ActiveRegionConfig:
    x_min: float = 0.16
    y_min: float = 0.22
    x_max: float = 0.84
    y_max: float = 0.86


@dataclass
class GestureConfig:
    gain: float = 1.0
    precision_gain: float = 0.15
    dead_zone: float = 0.0025
    dwell_enabled: bool = True
    dwell_time_ms: float = 650.0
    dwell_radius: float = 0.022
    swipe_velocity_threshold: float = 1.65
    swipe_cooldown_ms: float = 650.0
    pause_hold_ms: float = 1200.0
    radial_summon_hold_ms: float = 750.0
    scroll_gain: float = 26.0
    active_region: ActiveRegionConfig = field(default_factory=ActiveRegionConfig)
    bindings: Dict[str, Dict[str, str]] = field(default_factory=dict)


@dataclass
class AdaptersConfig:
    active_mode: str = "desktop"
    blender_host: str = "127.0.0.1"
    blender_port: int = 9450
    blender_protocol: str = "udp"
    modelling_transport: str = "auto"  # "auto" | "blender_udp" | "mouse_viewport"


@dataclass
class UIConfig:
    accent_preset: str = "cyan"
    overlay_enabled: bool = True
    overlay_mode: str = "full"  # "full" | "minimal" | "off"
    overlay_opacity: float = 0.92
    skeleton_mode: str = "light"  # "full" | "light" | "fingertips" | "off"
    preview_enabled: bool = True
    show_fps_hud: bool = True
    effects_tier: str = "auto"  # "auto" | "high" | "medium" | "low"
    start_minimized: bool = False
    start_with_windows: bool = False
    auto_pause_idle_sec: float = 30.0
    global_hotkey: str = "ctrl+alt+a"


@dataclass
class CalibrationConfig:
    profile_name: str = "default"
    hand_size_baseline: float = 0.18


@dataclass
class AirDeckConfig:
    camera: CameraConfig = field(default_factory=CameraConfig)
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    filters: FilterConfig = field(default_factory=FilterConfig)
    hand_state: HandStateConfig = field(default_factory=HandStateConfig)
    gesture: GestureConfig = field(default_factory=GestureConfig)
    adapters: AdaptersConfig = field(default_factory=AdaptersConfig)
    ui: UIConfig = field(default_factory=UIConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    result = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(result.get(k), dict):
            result[k] = _deep_merge(result[k], v)
        else:
            result[k] = v
    return result


def config_from_dict(data: Dict[str, Any]) -> AirDeckConfig:
    gesture_raw = dict(data.get("gesture", {}))
    ar_raw = gesture_raw.pop("active_region", {})
    return AirDeckConfig(
        camera=CameraConfig(**data.get("camera", {})),
        tracker=TrackerConfig(**data.get("tracker", {})),
        filters=FilterConfig(**data.get("filters", {})),
        hand_state=HandStateConfig(**data.get("hand_state", {})),
        gesture=GestureConfig(
            active_region=ActiveRegionConfig(**ar_raw),
            **gesture_raw,
        ),
        adapters=AdaptersConfig(**data.get("adapters", {})),
        ui=UIConfig(**data.get("ui", {})),
        calibration=CalibrationConfig(**data.get("calibration", {})),
    )


def load_config(config_path: Path | None = None) -> AirDeckConfig:
    """Load default_config.json and overlay user config if present."""
    with DEFAULT_CONFIG_PATH.open("r", encoding="utf-8") as f:
        default_data = json.load(f)

    target = config_path or (get_user_config_dir() / "config.json")
    if target.exists():
        try:
            with target.open("r", encoding="utf-8") as f:
                user_data = json.load(f)
            merged = _deep_merge(default_data, user_data)
            return config_from_dict(merged)
        except Exception as exc:
            logger.warning("Failed to parse user config %s: %s. Using defaults.", target, exc)

    return config_from_dict(default_data)


def save_config(cfg: AirDeckConfig, config_path: Path | None = None) -> Path:
    """Persist configuration to JSON."""
    target = config_path or (get_user_config_dir() / "config.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as f:
        json.dump(cfg.to_dict(), f, indent=2)
    logger.info("Saved configuration to %s", target)
    return target
