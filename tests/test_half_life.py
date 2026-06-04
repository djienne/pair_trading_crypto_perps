from __future__ import annotations

import numpy as np

from cetus8.strategy.cointegration import ar1_half_life


def test_half_life_positive_for_stationary_ar1():
    rng = np.random.default_rng(11)
    e = np.zeros(1000)
    for i in range(1, len(e)):
        e[i] = 0.9 * e[i - 1] + rng.normal(scale=0.1)
    rho, half_life = ar1_half_life(e)
    assert 0 < rho < 1
    assert 4 < half_life < 12
