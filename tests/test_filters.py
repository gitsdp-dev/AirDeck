"""Unit tests for One Euro Filter and Depth Kalman Filter."""

import numpy as np

from airdeck.core.filters import DepthKalmanFilter, VectorizedOneEuroFilter


def test_one_euro_reduces_jitter_at_rest():
    flt = VectorizedOneEuroFilter(shape=(21, 3), min_cutoff=1.0, beta=0.02)
    rng = np.random.default_rng(0)
    base = np.full((21, 3), 0.5, dtype=np.float32)
    outputs = []
    for i in range(40):
        noisy = base + rng.normal(0.0, 0.015, size=(21, 3)).astype(np.float32)
        outputs.append(flt.filter(noisy, i * (1.0 / 30.0)))

    raw_std = 0.015
    filtered_std = float(np.std(outputs[-15:]))
    assert filtered_std < raw_std * 0.65


def test_one_euro_predict_moves_along_velocity():
    flt = VectorizedOneEuroFilter(shape=(21, 3), min_cutoff=1.5, beta=0.05)
    last_filtered = None
    for i in range(10):
        pos = np.full((21, 3), 0.1 + i * 0.02, dtype=np.float32)
        last_filtered = flt.filter(pos, i * 0.033)
    last_t = 9 * 0.033
    pred = flt.predict(last_t + 0.016)
    assert pred is not None
    assert last_filtered is not None
    assert float(pred[0, 0]) > float(last_filtered[0, 0])


def test_depth_kalman_smooths_step_noise():
    kf = DepthKalmanFilter(process_noise=0.004, measurement_noise=0.05)
    rng = np.random.default_rng(1)
    vals = []
    for i in range(30):
        z = -0.2 + float(rng.normal(0.0, 0.05))
        vals.append(kf.update(z, i * 0.033))
    assert abs(vals[-1] - (-0.2)) < 0.08
