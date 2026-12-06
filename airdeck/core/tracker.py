"""Swappable hand-tracking inference backends (MediaPipe CPU + Synthetic test backend)."""

from __future__ import annotations

import logging
import math
import time
from abc import ABC, abstractmethod
from typing import List

import numpy as np

from airdeck.config import TrackerConfig
from airdeck.core.types import RawHandDetection

logger = logging.getLogger(__name__)


class HandTrackerBackend(ABC):
    """Abstract inference backend so ONNX Runtime / OpenVINO can be swapped in later."""

    @abstractmethod
    def detect(self, rgb_frame: np.ndarray, timestamp: float) -> List[RawHandDetection]:
        """Run hand landmark detection on an RGB uint8 image."""

    @abstractmethod
    def close(self) -> None:
        """Release model resources."""


class MediaPipeHandsBackend(HandTrackerBackend):
    """CPU-only MediaPipe Hands lite backend (max_num_hands=2, model_complexity=0)."""

    def __init__(self, cfg: TrackerConfig) -> None:
        import mediapipe as mp

        self._cfg = cfg
        self._mp_hands = mp.solutions.hands
        self._hands = self._mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=cfg.max_num_hands,
            model_complexity=cfg.model_complexity,
            min_detection_confidence=cfg.min_detection_confidence,
            min_tracking_confidence=cfg.min_tracking_confidence,
        )
        # Preallocated buffers to avoid per-frame allocations
        self._lm_buf = [np.zeros((21, 3), dtype=np.float32) for _ in range(2)]
        self._world_buf = [np.zeros((21, 3), dtype=np.float32) for _ in range(2)]

    def detect(self, rgb_frame: np.ndarray, timestamp: float) -> List[RawHandDetection]:
        # Use a non-writeable view so the caller's underlying buffer remains writeable
        ro_view = rgb_frame.view()
        ro_view.flags.writeable = False
        results = self._hands.process(ro_view)

        detections: List[RawHandDetection] = []
        if not results.multi_hand_landmarks:
            return detections

        handedness_list = results.multi_handedness or []
        world_list = results.multi_hand_world_landmarks or []

        for idx, hand_lm in enumerate(results.multi_hand_landmarks):
            if idx >= 2:
                break
            lm_arr = self._lm_buf[idx]
            for j, pt in enumerate(hand_lm.landmark):
                lm_arr[j, 0] = pt.x
                lm_arr[j, 1] = pt.y
                lm_arr[j, 2] = pt.z

            w_arr = self._world_buf[idx]
            if idx < len(world_list):
                for j, pt in enumerate(world_list[idx].landmark):
                    w_arr[j, 0] = pt.x
                    w_arr[j, 1] = pt.y
                    w_arr[j, 2] = pt.z
            else:
                w_arr.fill(0.0)

            label = "Right"
            score = 0.9
            if idx < len(handedness_list) and handedness_list[idx].classification:
                cls = handedness_list[idx].classification[0]
                label = cls.label or "Right"
                score = float(cls.score)

            detections.append(
                RawHandDetection(
                    landmarks=lm_arr.copy(),
                    world_landmarks=w_arr.copy(),
                    handedness_label=label,
                    score=score,
                )
            )
        return detections

    def close(self) -> None:
        if self._hands is not None:
            self._hands.close()
            self._hands = None


class SyntheticTrackerBackend(HandTrackerBackend):
    """Deterministic synthetic two-hand generator for webcam-free testing & benchmarking."""

    def __init__(self, scenario: str = "orbit_and_point") -> None:
        self._scenario = scenario
        self._t0 = time.perf_counter()

    def detect(self, rgb_frame: np.ndarray, timestamp: float) -> List[RawHandDetection]:
        t = timestamp - self._t0
        # Right hand moves in a smooth figure-8 and pinches periodically
        rx = 0.62 + 0.10 * math.sin(t * 1.4)
        ry = 0.48 + 0.08 * math.sin(t * 2.8)
        pinch_cycle = 0.5 * (1.0 + math.sin(t * 1.8))
        right_lm = self._make_hand(rx, ry, pinch_amount=pinch_cycle)

        # Left hand holds steady or enters precision fist periodically
        lx = 0.34 + 0.03 * math.cos(t * 0.9)
        ly = 0.52 + 0.03 * math.sin(t * 0.9)
        left_lm = self._make_hand(lx, ly, pinch_amount=0.15)

        return [
            RawHandDetection(
                landmarks=right_lm,
                world_landmarks=(right_lm - 0.5) * 0.25,
                handedness_label="Left",  # Mirrored label as MediaPipe outputs
                score=0.96,
            ),
            RawHandDetection(
                landmarks=left_lm,
                world_landmarks=(left_lm - 0.5) * 0.25,
                handedness_label="Right",
                score=0.95,
            ),
        ]

    @staticmethod
    def _make_hand(cx: float, cy: float, pinch_amount: float = 0.0) -> np.ndarray:
        lm = np.zeros((21, 3), dtype=np.float32)
        lm[0] = [cx, cy + 0.14, 0.0]  # wrist
        # Thumb
        lm[1] = [cx - 0.04, cy + 0.10, -0.01]
        lm[2] = [cx - 0.06, cy + 0.06, -0.01]
        lm[3] = [cx - 0.06, cy + 0.02, -0.01]
        # Index
        lm[5] = [cx - 0.03, cy + 0.02, 0.0]
        lm[6] = [cx - 0.03, cy - 0.04, 0.0]
        lm[7] = [cx - 0.03, cy - 0.09, 0.0]
        lm[8] = [cx - 0.03, cy - 0.13, 0.0]
        # Interpolate thumb tip toward index tip by pinch_amount
        lm[4] = lm[8] * pinch_amount + np.array([cx - 0.08, cy - 0.02, -0.01], dtype=np.float32) * (1.0 - pinch_amount)

        # Middle, ring, pinky
        for finger_idx, x_off in enumerate((0.0, 0.03, 0.06)):
            base = 9 + finger_idx * 4
            lm[base] = [cx + x_off, cy + 0.02, 0.0]
            lm[base + 1] = [cx + x_off, cy - 0.04, 0.0]
            lm[base + 2] = [cx + x_off, cy - 0.08, 0.0]
            lm[base + 3] = [cx + x_off, cy - 0.11, 0.0]
        return lm

    def close(self) -> None:
        pass


def create_tracker_backend(cfg: TrackerConfig, synthetic: bool = False) -> HandTrackerBackend:
    if synthetic or cfg.backend == "synthetic":
        logger.info("Using SyntheticTrackerBackend.")
        return SyntheticTrackerBackend()
    if cfg.backend == "mediapipe_cpu":
        logger.info("Using MediaPipeHandsBackend (CPU, lite complexity=%d).", cfg.model_complexity)
        return MediaPipeHandsBackend(cfg)
    raise ValueError(f"Unsupported tracker backend: {cfg.backend}")
