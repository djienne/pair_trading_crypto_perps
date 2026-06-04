from __future__ import annotations

import math

import numpy as np
import pandas as pd


def unit_daily_sigma(mark_a: pd.Series, mark_b: pd.Series, beta_abs: float, lookback_days: int) -> float:
    hours = lookback_days * 24
    a = mark_a.tail(hours + 1).astype(float)
    b = mark_b.tail(hours + 1).astype(float)
    if len(a) < hours + 1 or len(b) < hours + 1:
        return math.nan
    ra = np.log(a).diff()
    rb = np.log(b).diff()
    w_a = 1.0 / (1.0 + beta_abs)
    w_b = beta_abs / (1.0 + beta_abs)
    unit = w_a * ra - w_b * rb
    daily = unit.dropna().groupby(unit.dropna().index.floor("D")).sum()
    return float(daily.std(ddof=1))


def gross_notional(equity: float, sigma_day: float, cfg: dict) -> float | None:
    if not math.isfinite(sigma_day) or sigma_day <= 0.0:
        return None
    cap = float(cfg["pair_gross_cap_equity_fraction"]) * equity
    var_sized = float(cfg["pair_var_budget_equity_fraction"]) * equity / (float(cfg["var_confidence_z"]) * sigma_day)
    return float(min(cap, var_sized))


def leg_notionals(gross: float, beta_abs: float) -> tuple[float, float]:
    n_a = gross / (1.0 + beta_abs)
    n_b = beta_abs * gross / (1.0 + beta_abs)
    return float(n_a), float(n_b)
