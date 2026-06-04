from __future__ import annotations

import numpy as np

from cetus8.strategy.cointegration import johansen_rank_one


def test_johansen_detects_simple_cointegration():
    rng = np.random.default_rng(7)
    x = np.cumsum(rng.normal(size=500))
    y = 1.2 * x + rng.normal(scale=0.2, size=500)
    assert johansen_rank_one(y, x, det_order=0, k_ar_diff=2)
