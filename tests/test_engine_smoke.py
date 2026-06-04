from __future__ import annotations

import numpy as np
import pandas as pd

from cetus8.backtest.engine import BacktestEngine
from cetus8.config import load_config
from cetus8.constants import EXPECTED_SYMBOLS
from cetus8.schemas import FormationResult


def _synthetic_clean(symbol: str, index: pd.DatetimeIndex, offset: float) -> pd.DataFrame:
    price = 100.0 + offset + np.linspace(0.0, 1.0, len(index))
    return pd.DataFrame(
        {
            "timestamp": index,
            "symbol": symbol,
            "trade_open": price,
            "trade_high": price * 1.01,
            "trade_low": price * 0.99,
            "trade_close": price,
            "trade_volume_base": 1000.0,
            "trade_volume_quote": 1_000_000.0,
            "trade_num_trades": 100,
            "mark_open": price,
            "mark_high": price * 1.01,
            "mark_low": price * 0.99,
            "mark_close": price,
            "book_bid_median": price * 0.999,
            "book_ask_median": price * 1.001,
            "book_spread_bps_median": 2.0,
            "bookticker_obs_count": 10,
            "funding_rate": 0.0,
            "is_funding_timestamp": False,
            "raw_trade_valid": True,
            "raw_mark_valid": True,
            "raw_bookticker_valid": True,
            "raw_funding_valid": True,
            "symbol_tradeable": True,
            "valid_for_signal": True,
            "valid_for_execution": True,
            "valid_for_formation_price": True,
            "valid_for_formation_spread": True,
            "isolated_interpolated_mark_gap": False,
        }
    )


def test_engine_writes_locked_outputs(tmp_path, monkeypatch):
    cfg = load_config("configs/cetus8_locked.yaml")
    cfg.data["calendar"]["data_start"] = "2021-01-04 00:00:00"
    cfg.data["calendar"]["trading_start"] = "2021-01-04 00:00:00"
    cfg.data["calendar"]["trading_end"] = "2021-01-05 22:00:00"
    cfg.data["calendar"]["terminal_liquidation_time"] = "2021-01-05 23:00:00"
    cfg.data["calendar"]["no_new_entries_after"] = "2021-01-05 00:00:00"
    cfg.data["kalman"]["z_window_hours"] = 5
    cfg.data["sizing"]["lookback_days"] = 1
    clean_dir = tmp_path / "clean"
    clean_dir.mkdir()
    index = pd.date_range("2021-01-04 00:00:00", periods=48, freq="h", tz="UTC")
    for i, symbol in enumerate(EXPECTED_SYMBOLS):
        _synthetic_clean(symbol, index, float(i)).to_parquet(clean_dir / f"{symbol}_1h.parquet", index=False)

    def fake_hourly_index(start, end):
        return index

    def fake_formation(config, clean, when):
        return [
            FormationResult(
                pair_id="P1",
                asset_a="ETHUSDT",
                asset_b="BTCUSDT",
                formation_time=when,
                selected=True,
                reason="selected",
                alpha_180=0.0,
                beta_180=1.0,
                beta_90=1.0,
                residual_variance=0.01,
                adf_pvalue=0.001,
                holm_pvalue=0.001,
                johansen_rank_one=True,
                half_life_hours=24.0,
                spread_vol_to_cost=4.0,
                min_median_quote_volume=1_000_000.0,
            )
        ]

    monkeypatch.setattr("cetus8.backtest.engine.hourly_index", fake_hourly_index)
    monkeypatch.setattr("cetus8.backtest.engine.run_formation", fake_formation)
    run_dir = tmp_path / "run"
    BacktestEngine(cfg, clean_dir=clean_dir).run(run_dir)
    for name in [
        "config_used.yaml",
        "config_sha256.txt",
        "equity_curve.csv",
        "hourly_positions.csv",
        "trades.csv",
        "orders.csv",
        "funding.csv",
        "fees.csv",
        "formation_log.csv",
        "pair_week_log.csv",
        "exposure_by_symbol.csv",
        "exceptions.csv",
        "spread_diagnostics.csv",
        "metrics.json",
    ]:
        assert (run_dir / name).exists()
