import numpy as np
import pandas as pd

from cetus8.config import load_config
from cetus8.constants import CONFIG_PATH
from cetus8.research.pair_backtest import _formation, simulate_pair


def _synthetic_pair_frame(hours: int = 200 * 24, seed: int = 7) -> pd.DataFrame:
    """A deterministic, cointegrated synthetic pair frame with the columns
    simulate_pair/_formation expect. y = 0.5*x + stationary OU noise."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2020-06-01 00:00:00", periods=hours, freq="h", tz="UTC")
    logx = np.cumsum(rng.normal(0.0, 0.01, size=hours)) + 8.0
    # stationary spread component (mean-reverting), keeps y,x cointegrated
    spread = np.zeros(hours)
    for i in range(1, hours):
        spread[i] = 0.97 * spread[i - 1] + rng.normal(0.0, 0.02)
    logy = 1.0 + 0.5 * logx + spread
    a_close = np.exp(logy)
    b_close = np.exp(logx)
    cols = {}
    for tag, close in (("a", a_close), ("b", b_close)):
        cols[f"trade_open_{tag}"] = close
        cols[f"mark_close_{tag}"] = close
        cols[f"trade_volume_quote_{tag}"] = np.full(hours, 1_000_000.0)
        cols[f"funding_rate_{tag}"] = np.zeros(hours)
        cols[f"is_funding_timestamp_{tag}"] = np.zeros(hours, dtype=bool)
        cols[f"valid_for_signal_{tag}"] = np.ones(hours, dtype=bool)
        cols[f"valid_for_execution_{tag}"] = np.ones(hours, dtype=bool)
        cols[f"valid_for_formation_price_{tag}"] = np.ones(hours, dtype=bool)
    return pd.DataFrame(cols, index=idx)


def test_medium_formation_selects_cointegrated_pair():
    cfg = load_config(CONFIG_PATH)
    df = _synthetic_pair_frame()
    ts = df.index[180 * 24 + 5]  # enough history for a 180-day window
    result = _formation(df, ts, cfg, mode="medium")
    assert result is not None
    assert "beta" in result and "half_life" in result
    assert result["adf_pvalue"] is not None and result["adf_pvalue"] <= 0.10
    # medium intentionally skips beta-stability / vol-to-cost (Johansen too)
    assert result["johansen_rank_one"] is None
    assert result["vol_to_cost"] is None


def test_simulate_pair_accepts_medium_mode_and_runs():
    cfg = load_config(CONFIG_PATH)
    cfg.data["kalman"]["z_window_hours"] = 168
    cfg.data["trading"]["entry_z_abs"] = 2.0
    cfg.data["trading"]["exit_z_abs"] = 0.0
    df = _synthetic_pair_frame()
    # widen the trading window so the synthetic frame is in range
    cfg.data["calendar"]["data_start"] = "2020-06-01 00:00:00"
    cfg.data["calendar"]["trading_start"] = "2021-01-01 00:00:00"
    cfg.data["calendar"]["trading_end"] = str(df.index[-1])
    cfg.data["calendar"]["no_new_entries_after"] = str(df.index[-1])
    sim = simulate_pair(cfg, "SYN", df, formation_mode="medium", side_filter="both")
    assert "equity_rows" in sim and len(sim["equity_rows"]) > 0
    eq = pd.DataFrame(sim["equity_rows"])
    assert np.isfinite(eq["equity"].to_numpy()).all()
