from __future__ import annotations

import math

import numpy as np
from scipy.stats import norm, skew, kurtosis


def probabilistic_sharpe_ratio(returns, benchmark_sr: float = 0.0, periods_per_year: float = 365.25 * 24.0) -> float:
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    n = len(r)
    if n < 3 or r.std(ddof=1) == 0.0:
        return 0.0
    sr = r.mean() / r.std(ddof=1) * math.sqrt(periods_per_year)
    gamma3 = skew(r)
    gamma4 = kurtosis(r, fisher=False)
    denom = math.sqrt(max(1e-12, 1.0 - gamma3 * sr + ((gamma4 - 1.0) / 4.0) * sr * sr))
    z = (sr - benchmark_sr) * math.sqrt(n - 1) / denom
    return float(norm.cdf(z))


def deflated_sharpe_ratio(returns, trial_count: int = 1) -> float:
    return probabilistic_sharpe_ratio(returns, benchmark_sr=0.0) if trial_count <= 1 else 0.0
