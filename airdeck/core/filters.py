"""One Euro Filter (vectorized per-hand) and Kalman Depth/Velocity Filter."""

from __future__ import annotations

import math
from typing import Optional

import numpy as np


def _smoothing_factor(dt: float, cutoff: float) -> float:
    r = 2.0 * math.pi * cutoff * dt
    return r / (r + 1.0)


class VectorizedOneEuroFilter:
    """One Euro Filter operating on an arbitrary numpy array shape (e.g. (21, 3))."""

    def __init__(
        self,
        shape: tuple[int, ...] = (21, 3),
        min_cutoff: float = 1.2,
        beta: float = 0.035,
        d_cutoff: float = 1.0,
    ) -> None:
        self.shape = shape
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._x_prev: Optional[np.ndarray] = None
        self._dx_prev: Optional[np.ndarray] = None
        self._t_prev: Optional[float] = None

    def reset(self) -> None:
        self._x_prev = None
        self._dx_prev = None
        self._t_prev = None

    def update_params(self, min_cutoff: float, beta: float, d_cutoff: float = 1.0) -> None:
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff

    def filter(self, x: np.ndarray, timestamp: float) -> np.ndarray:
        """Filter sample x at monotonic timestamp (seconds)."""
        if self._x_prev is None or self._t_prev is None:
            self._x_prev = x.astype(np.float32, copy=True)
            self._dx_prev = np.zeros_like(self._x_prev)
            self._t_prev = timestamp
            return self._x_prev.copy()

        dt = max(1e-4, timestamp - self._t_prev)
        self._t_prev = timestamp

        # Derivative estimation
        dx = (x - self._x_prev) / dt
        alpha_d = _smoothing_factor(dt, self.d_cutoff)
        dx_hat = alpha_d * dx + (1.0 - alpha_d) * self._dx_prev

        # Adaptive cutoff per coordinate
        cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
        r = 2.0 * math.pi * cutoff * dt
        alpha = r / (r + 1.0)

        x_hat = alpha * x + (1.0 - alpha) * self._x_prev
        self._x_prev = x_hat.astype(np.float32, copy=False)
        self._dx_prev = dx_hat.astype(np.float32, copy=False)
        return self._x_prev.copy()

    def predict(self, timestamp: float, max_horizon: float = 0.032, min_speed: float = 0.06) -> Optional[np.ndarray]:
        """Linearly predict position between inference frames using filtered velocity (suppressed at rest)."""
        if self._x_prev is None or self._dx_prev is None or self._t_prev is None:
            return None
        dt = max(0.0, min(max_horizon, timestamp - self._t_prev))
        speed = np.abs(self._dx_prev)
        # Gate out low-speed resting jitter so the cursor stays rock-steady
        vel = np.where(speed > min_speed, self._dx_prev, 0.0)
        return (self._x_prev + vel * dt).astype(np.float32)

    @property
    def velocity(self) -> np.ndarray:
        if self._dx_prev is None:
            return np.zeros(self.shape, dtype=np.float32)
        return self._dx_prev


class DepthKalmanFilter:
    """1D constant-velocity Kalman filter for relative hand depth (Z)."""

    def __init__(self, process_noise: float = 0.004, measurement_noise: float = 0.04) -> None:
        self.q = process_noise
        self.r = measurement_noise
        self._x = np.array([0.0, 0.0], dtype=np.float64)  # [z, vz]
        self._p = np.eye(2, dtype=np.float64)
        self._t_prev: Optional[float] = None
        self._initialized = False

    def reset(self) -> None:
        self._x[:] = 0.0
        self._p = np.eye(2, dtype=np.float64)
        self._t_prev = None
        self._initialized = False

    def update(self, z_measurement: float, timestamp: float) -> float:
        if not self._initialized or self._t_prev is None:
            self._x[0] = z_measurement
            self._x[1] = 0.0
            self._t_prev = timestamp
            self._initialized = True
            return float(z_measurement)

        dt = max(1e-4, min(0.25, timestamp - self._t_prev))
        self._t_prev = timestamp

        # State transition
        F = np.array([[1.0, dt], [0.0, 1.0]], dtype=np.float64)
        Q = np.array([[self.q * dt * dt, 0.0], [0.0, self.q]], dtype=np.float64)
        self._x = F @ self._x
        self._p = F @ self._p @ F.T + Q

        # Measurement update H = [1, 0]
        y = z_measurement - self._x[0]
        s = self._p[0, 0] + self.r
        k0 = self._p[0, 0] / s
        k1 = self._p[1, 0] / s
        self._x[0] += k0 * y
        self._x[1] += k1 * y

        p00, p01 = self._p[0, 0], self._p[0, 1]
        p10, p11 = self._p[1, 0], self._p[1, 1]
        self._p[0, 0] = (1.0 - k0) * p00
        self._p[0, 1] = (1.0 - k0) * p01
        self._p[1, 0] = p10 - k1 * p00
        self._p[1, 1] = p11 - k1 * p01

        return float(self._x[0])
