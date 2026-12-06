"""Calibration wizard state machine and per-user profile persistence."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import List, Optional

from airdeck.config import ActiveRegionConfig, AirDeckConfig, get_user_config_dir
from airdeck.core.types import FilteredHand

logger = logging.getLogger(__name__)


class CalibrationStep(str, Enum):
    IDLE = "IDLE"
    OPEN_PALM = "OPEN_PALM"
    FIST = "FIST"
    PINCH = "PINCH"
    ACTIVE_REGION = "ACTIVE_REGION"
    COMPLETE = "COMPLETE"


@dataclass
class CalibrationResult:
    hand_size_baseline: float
    pinch_close_threshold: float
    pinch_release_threshold: float
    active_region: ActiveRegionConfig


class CalibrationSession:
    """Collects landmark samples across wizard steps to personalize thresholds."""

    def __init__(self, samples_per_step: int = 25) -> None:
        self.step = CalibrationStep.IDLE
        self._samples_per_step = samples_per_step
        self._hand_sizes: List[float] = []
        self._open_pinch_dists: List[float] = []
        self._closed_pinch_dists: List[float] = []
        self._region_xs: List[float] = []
        self._region_ys: List[float] = []
        self._step_count = 0

    def start(self) -> None:
        self.step = CalibrationStep.OPEN_PALM
        self._hand_sizes.clear()
        self._open_pinch_dists.clear()
        self._closed_pinch_dists.clear()
        self._region_xs.clear()
        self._region_ys.clear()
        self._step_count = 0

    @property
    def progress(self) -> float:
        if self.step in (CalibrationStep.IDLE, CalibrationStep.COMPLETE):
            return 1.0 if self.step == CalibrationStep.COMPLETE else 0.0
        return min(1.0, self._step_count / max(1, self._samples_per_step))

    def feed(self, hand: Optional[FilteredHand]) -> CalibrationStep:
        if self.step in (CalibrationStep.IDLE, CalibrationStep.COMPLETE):
            return self.step
        if hand is None or not hand.visible or hand.is_held:
            return self.step

        if self.step == CalibrationStep.OPEN_PALM:
            self._hand_sizes.append(hand.hand_size)
            self._open_pinch_dists.append(hand.pinch_distance)
            self._step_count += 1
            if self._step_count >= self._samples_per_step:
                self.step = CalibrationStep.FIST
                self._step_count = 0

        elif self.step == CalibrationStep.FIST:
            if hand.is_fist or not hand.fingers_up[1]:
                self._step_count += 1
            if self._step_count >= self._samples_per_step:
                self.step = CalibrationStep.PINCH
                self._step_count = 0

        elif self.step == CalibrationStep.PINCH:
            self._closed_pinch_dists.append(hand.pinch_distance)
            self._step_count += 1
            if self._step_count >= self._samples_per_step:
                self.step = CalibrationStep.ACTIVE_REGION
                self._step_count = 0

        elif self.step == CalibrationStep.ACTIVE_REGION:
            self._region_xs.append(float(hand.index_tip[0]))
            self._region_ys.append(float(hand.index_tip[1]))
            self._step_count += 1
            if self._step_count >= self._samples_per_step * 2:
                self.step = CalibrationStep.COMPLETE

        return self.step

    def compute_result(self) -> CalibrationResult:
        baseline = sum(self._hand_sizes) / len(self._hand_sizes) if self._hand_sizes else 0.18
        open_p = sum(self._open_pinch_dists) / len(self._open_pinch_dists) if self._open_pinch_dists else 0.65
        closed_p = min(self._closed_pinch_dists) if self._closed_pinch_dists else 0.15

        close_thr = max(0.18, min(0.32, closed_p + (open_p - closed_p) * 0.25))
        release_thr = max(close_thr + 0.10, min(0.55, close_thr + 0.15))

        if len(self._region_xs) >= 10:
            xmin = max(0.05, min(0.35, min(self._region_xs)))
            xmax = min(0.95, max(0.65, max(self._region_xs)))
            ymin = max(0.05, min(0.35, min(self._region_ys)))
            ymax = min(0.95, max(0.65, max(self._region_ys)))
        else:
            xmin, ymin, xmax, ymax = 0.20, 0.20, 0.80, 0.80

        return CalibrationResult(
            hand_size_baseline=round(baseline, 4),
            pinch_close_threshold=round(close_thr, 3),
            pinch_release_threshold=round(release_thr, 3),
            active_region=ActiveRegionConfig(
                x_min=round(xmin, 3),
                y_min=round(ymin, 3),
                x_max=round(xmax, 3),
                y_max=round(ymax, 3),
            ),
        )


def apply_calibration(cfg: AirDeckConfig, res: CalibrationResult, profile_name: str = "default") -> None:
    cfg.calibration.profile_name = profile_name
    cfg.calibration.hand_size_baseline = res.hand_size_baseline
    cfg.hand_state.pinch_close_threshold = res.pinch_close_threshold
    cfg.hand_state.pinch_release_threshold = res.pinch_release_threshold
    cfg.gesture.active_region = res.active_region

    profile_dir = get_user_config_dir() / "profiles"
    profile_dir.mkdir(parents=True, exist_ok=True)
    path = profile_dir / f"{profile_name}.json"
    with path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "profile_name": profile_name,
                "hand_size_baseline": res.hand_size_baseline,
                "pinch_close_threshold": res.pinch_close_threshold,
                "pinch_release_threshold": res.pinch_release_threshold,
                "active_region": {
                    "x_min": res.active_region.x_min,
                    "y_min": res.active_region.y_min,
                    "x_max": res.active_region.x_max,
                    "y_max": res.active_region.y_max,
                },
            },
            f,
            indent=2,
        )
    logger.info("Saved calibration profile '%s' to %s", profile_name, path)
