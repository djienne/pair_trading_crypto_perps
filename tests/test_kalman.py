from __future__ import annotations

import math

from cetus8.strategy.kalman import KalmanSpread


def test_kalman_waits_for_z_window_then_scores():
    k = KalmanSpread(beta=1.0, alpha=0.0, residual_variance=0.01, z_window=5)
    out = None
    for i in range(5):
        out = k.update(math.log(100 + i) + ((-1) ** i) * 0.01, math.log(100 + i))
    assert out is not None
    assert out["z_signal"] is not None
