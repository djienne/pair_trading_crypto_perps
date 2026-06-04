import numpy as np
import pandas as pd

from cetus8.diagnostics.synthetic_ou import (
    fit_ar1,
    synthetic_ou_from_spreads,
)


def _ou_week(rho: float, sigma: float, mu: float, hours: int, seed: int) -> pd.Series:
    rng = np.random.default_rng(seed)
    s = np.zeros(hours)
    s[0] = mu
    for i in range(1, hours):
        s[i] = mu + rho * (s[i - 1] - mu) + rng.normal(0.0, sigma)
    return pd.Series(s)


def test_fit_ar1_recovers_persistence():
    s = _ou_week(rho=0.9, sigma=0.01, mu=0.0, hours=4000, seed=1)
    params = fit_ar1(s)
    assert 0.8 < params["rho"] < 0.97
    assert params["half_life"] > 0
    assert params["stationary_std"] > params["sigma"]  # stationary std inflates with persistence


def test_synthetic_ou_outputs_per_week_with_rules():
    # three Monday-anchored weeks of a persistent, large-amplitude spread
    frames = []
    for w, start in enumerate(["2021-01-04", "2021-01-11", "2021-01-18"]):
        idx = pd.date_range(start=f"{start} 00:00:00", periods=168, freq="h", tz="UTC")
        spread = _ou_week(rho=0.95, sigma=0.05, mu=0.0, hours=168, seed=w + 10)
        frames.append(pd.DataFrame({"timestamp": idx, "spread": spread.to_numpy()}))
    spreads = pd.concat(frames, ignore_index=True)

    out = synthetic_ou_from_spreads(
        spreads, paths_per_week=200, entry_z=2.0, exit_z=0.0, stop_z=4.0, round_trip_cost=0.0
    )
    assert not out.empty
    expected_cols = {
        "pair_id", "week_start", "hours", "paths", "rho", "half_life", "sigma",
        "entry_fraction", "sharpe", "drawdown_p05", "hit_rate", "return_on_cost",
    }
    assert expected_cols.issubset(set(out.columns))
    assert (out["hours"] == 168).all()
    assert ((out["hit_rate"] >= 0.0) & (out["hit_rate"] <= 1.0)).all()
    assert ((out["entry_fraction"] >= 0.0) & (out["entry_fraction"] <= 1.0)).all()
    assert out["sharpe"].notna().all()


def test_synthetic_ou_empty_input():
    out = synthetic_ou_from_spreads(pd.DataFrame(columns=["timestamp", "spread"]))
    assert out.empty
