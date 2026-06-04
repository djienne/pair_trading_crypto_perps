from __future__ import annotations

import math

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.vector_ar.vecm import coint_johansen


def ols_alpha_beta(y: np.ndarray, x: np.ndarray) -> tuple[float, float, np.ndarray]:
    mask = np.isfinite(y) & np.isfinite(x)
    yv = np.asarray(y[mask], dtype=float)
    xv = np.asarray(x[mask], dtype=float)
    if len(yv) < 3:
        raise ValueError("not enough observations for OLS")
    xmat = np.column_stack([np.ones(len(xv)), xv])
    alpha, beta = np.linalg.lstsq(xmat, yv, rcond=None)[0]
    residuals = yv - alpha - beta * xv
    return float(alpha), float(beta), residuals


def adf_pvalue(residuals: np.ndarray, lags: int = 24, regression: str = "c") -> float:
    result = adfuller(residuals, maxlag=lags, regression=regression, autolag=None)
    return float(result[1])


def holm_bonferroni(pvalues: dict[str, float], alpha: float = 0.05) -> dict[str, tuple[float, bool]]:
    ordered = sorted(pvalues.items(), key=lambda item: item[1])
    m = len(ordered)
    adjusted: dict[str, tuple[float, bool]] = {}
    blocked = False
    for rank, (key, pvalue) in enumerate(ordered, start=1):
        adj = min(1.0, (m - rank + 1) * pvalue)
        threshold = alpha / (m - rank + 1)
        reject = (not blocked) and pvalue <= threshold
        if not reject:
            blocked = True
        adjusted[key] = (adj, reject)
    return adjusted


def johansen_rank_one(y: np.ndarray, x: np.ndarray, det_order: int = 0, k_ar_diff: int = 24) -> bool:
    endog = np.column_stack([y, x])
    result = coint_johansen(endog, det_order=det_order, k_ar_diff=k_ar_diff)
    trace_stats = result.lr1
    crit_95 = result.cvt[:, 1]
    return bool(trace_stats[0] > crit_95[0] and trace_stats[1] <= crit_95[1])


def ar1_half_life(residuals: np.ndarray) -> tuple[float, float]:
    prev = residuals[:-1]
    curr = residuals[1:]
    xmat = np.column_stack([np.ones(len(prev)), prev])
    c, rho = np.linalg.lstsq(xmat, curr, rcond=None)[0]
    if not (0.0 < rho < 1.0):
        return float(rho), math.inf
    half_life = -math.log(2.0) / math.log(float(rho))
    return float(rho), float(half_life)


def daily_residual_change_std(residuals: pd.Series) -> float:
    if residuals.empty:
        return math.nan
    hourly_diff = residuals.diff()
    daily_change = hourly_diff.groupby(hourly_diff.index.floor("D")).sum(min_count=1)
    return float(daily_change.std(ddof=1))
