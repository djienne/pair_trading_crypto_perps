from __future__ import annotations

import numpy as np

from cetus8.strategy.cointegration import ols_alpha_beta


def test_ols_recovers_beta():
    x = np.arange(100, dtype=float)
    y = 2.0 + 1.5 * x
    alpha, beta, residuals = ols_alpha_beta(y, x)
    assert abs(alpha - 2.0) < 1e-10
    assert abs(beta - 1.5) < 1e-10
    assert abs(residuals).max() < 1e-10
