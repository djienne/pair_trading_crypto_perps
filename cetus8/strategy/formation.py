from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from cetus8.config import LockedConfig
from cetus8.constants import EXPECTED_PAIRS, ROUND_TRIP_LOG_COST, resolve_clean_dir
from cetus8.schemas import FormationResult
from cetus8.strategy.cointegration import (
    adf_pvalue,
    ar1_half_life,
    daily_residual_change_std,
    holm_bonferroni,
    johansen_rank_one,
    ols_alpha_beta,
)


def load_clean_data(config: LockedConfig, clean_dir: Path | None = None) -> dict[str, pd.DataFrame]:
    clean_dir = resolve_clean_dir(clean_dir)
    out = {}
    for symbol in config.data["symbols"]:
        df = pd.read_parquet(clean_dir / f"{symbol}_1h.parquet")
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        df = df.set_index("timestamp").sort_index()
        out[symbol] = df
    return out


def max_consecutive_false(mask: pd.Series) -> int:
    bad = ~mask.astype(bool)
    if bad.empty or not bad.any():
        return 0
    groups = (bad != bad.shift(fill_value=False)).cumsum()
    return int(bad[bad].groupby(groups).size().max())


def _window(df: pd.DataFrame, end_exclusive: pd.Timestamp, hours: int) -> pd.DataFrame:
    start = end_exclusive - pd.Timedelta(hours=hours)
    return df.loc[(df.index >= start) & (df.index < end_exclusive)]


def _reject(pair_id: str, spec: dict, when: pd.Timestamp, reason: str) -> FormationResult:
    return FormationResult(pair_id, spec["A"], spec["B"], when, False, reason)


def evaluate_pair(
    config: LockedConfig, clean: dict[str, pd.DataFrame], pair_id: str, when: pd.Timestamp
) -> FormationResult:
    spec = EXPECTED_PAIRS[pair_id]
    fcfg = config.data["formation"]
    a = clean[spec["A"]]
    b = clean[spec["B"]]
    window_hours = int(fcfg["window_days"] * 24)
    lookback_hours = int(fcfg["volume_lookback_days"] * 24)
    min_history_hours = int(fcfg["min_history_days"] * 24)
    end_exclusive = when
    if len(a.loc[a.index < end_exclusive]) < min_history_hours or len(b.loc[b.index < end_exclusive]) < min_history_hours:
        return _reject(pair_id, spec, when, "min_history")
    aw = _window(a, end_exclusive, window_hours)
    bw = _window(b, end_exclusive, window_hours)
    if len(aw) != window_hours or len(bw) != window_hours:
        return _reject(pair_id, spec, when, "formation_window_length")
    if max_consecutive_false(aw["valid_for_formation_price"]) > int(fcfg["max_consecutive_price_gap_hours"]):
        return _reject(pair_id, spec, when, "asset_a_price_gap")
    if max_consecutive_false(bw["valid_for_formation_price"]) > int(fcfg["max_consecutive_price_gap_hours"]):
        return _reject(pair_id, spec, when, "asset_b_price_gap")
    if not aw["valid_for_formation_price"].all() or not bw["valid_for_formation_price"].all():
        return _reject(pair_id, spec, when, "formation_price_invalid")

    al = _window(a, end_exclusive, lookback_hours)
    bl = _window(b, end_exclusive, lookback_hours)
    for label, leg in [("asset_a", al), ("asset_b", bl)]:
        median_quote = float(leg["trade_volume_quote"].median())
        p05_quote = float(leg["trade_volume_quote"].quantile(0.05))
        spread_median = float(leg["book_spread_bps_median"].median())
        coverage = float(leg["valid_for_formation_spread"].mean())
        if median_quote < float(fcfg["median_hourly_quote_volume_min"]):
            return _reject(pair_id, spec, when, f"{label}_median_volume")
        if p05_quote < float(fcfg["p05_hourly_quote_volume_min"]):
            return _reject(pair_id, spec, when, f"{label}_p05_volume")
        if spread_median > float(fcfg["median_spread_bps_max"]):
            return _reject(pair_id, spec, when, f"{label}_spread")
        if coverage < float(fcfg["bookticker_hourly_coverage_min"]):
            return _reject(pair_id, spec, when, f"{label}_bookticker_coverage")

    y = np.log(aw["mark_close"].to_numpy(dtype=float))
    x = np.log(bw["mark_close"].to_numpy(dtype=float))
    alpha, beta, residuals = ols_alpha_beta(y, x)
    if not (float(fcfg["beta_min"]) <= beta <= float(fcfg["beta_max"])):
        return _reject(pair_id, spec, when, "beta_range")
    pvalue = adf_pvalue(residuals, int(fcfg["adf_lags"]), str(fcfg["adf_regression"]))
    jrank = johansen_rank_one(y, x, int(fcfg["johansen_det_order"]), int(fcfg["johansen_k_ar_diff"]))
    rho, half_life = ar1_half_life(residuals)
    if not math.isfinite(half_life):
        return _reject(pair_id, spec, when, "half_life_rho")
    if not (float(fcfg["half_life_min_hours"]) <= half_life <= float(fcfg["half_life_max_hours"])):
        return _reject(pair_id, spec, when, "half_life_range")
    w90 = int(90 * 24)
    alpha90, beta90, _ = ols_alpha_beta(y[-w90:], x[-w90:])
    ratio = beta90 / beta
    if not (float(fcfg["beta_stability_ratio_min"]) <= ratio <= float(fcfg["beta_stability_ratio_max"])):
        return _reject(pair_id, spec, when, "beta_stability")
    residual_series = pd.Series(residuals, index=aw.index[-len(residuals) :])
    daily_std = daily_residual_change_std(residual_series)
    vol_to_cost = daily_std / ROUND_TRIP_LOG_COST
    if not (math.isfinite(vol_to_cost) and vol_to_cost >= float(fcfg["spread_vol_to_cost_min"])):
        return _reject(pair_id, spec, when, "spread_vol_to_cost")
    return FormationResult(
        pair_id=pair_id,
        asset_a=spec["A"],
        asset_b=spec["B"],
        formation_time=when,
        selected=False,
        reason="candidate",
        alpha_180=alpha,
        beta_180=beta,
        beta_90=beta90,
        residual_variance=float(np.var(residuals, ddof=1)),
        adf_pvalue=pvalue,
        johansen_rank_one=jrank,
        half_life_hours=half_life,
        spread_vol_to_cost=vol_to_cost,
        min_median_quote_volume=float(min(al["trade_volume_quote"].median(), bl["trade_volume_quote"].median())),
    )


def run_formation(config: LockedConfig, clean: dict[str, pd.DataFrame], when: pd.Timestamp) -> list[FormationResult]:
    prelim = [evaluate_pair(config, clean, pair_id, when) for pair_id in EXPECTED_PAIRS]
    candidates = [r for r in prelim if r.reason == "candidate"]
    holm = holm_bonferroni({r.pair_id: float(r.adf_pvalue) for r in candidates}, float(config.data["formation"]["holm_alpha"]))
    passed: list[FormationResult] = []
    for result in prelim:
        if result.reason != "candidate":
            continue
        result.holm_pvalue, holm_reject = holm[result.pair_id]
        if not holm_reject:
            result.reason = "holm_adf"
            continue
        if not result.johansen_rank_one:
            result.reason = "johansen"
            continue
        result.reason = "passed"
        result.rank_tuple = (
            result.holm_pvalue,
            abs(math.log(float(result.half_life_hours) / 48.0)),
            -float(result.spread_vol_to_cost),
            -float(result.min_median_quote_volume),
            int(result.pair_id[1:]),
        )
        passed.append(result)
    selected: list[FormationResult] = []
    used_symbols: set[str] = set()
    for result in sorted(passed, key=lambda r: r.rank_tuple):
        if len(selected) >= int(config.data["trading"]["max_active_pairs"]):
            break
        if result.asset_a in used_symbols or result.asset_b in used_symbols:
            result.reason = "symbol_conflict"
            continue
        result.selected = True
        result.reason = "selected"
        used_symbols.update([result.asset_a, result.asset_b])
        selected.append(result)
    return prelim
