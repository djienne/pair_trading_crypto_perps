from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew

from cetus8.diagnostics.drawdowns import max_drawdown


def cpcv_blocks(index: pd.DatetimeIndex, n_blocks: int) -> list[pd.DatetimeIndex]:
    positions = np.arange(len(index))
    chunks = np.array_split(positions, n_blocks)
    return [index[chunk] for chunk in chunks]


def _sortino(returns: pd.Series) -> float:
    downside = returns[returns < 0].std(ddof=1)
    if downside is None or downside == 0 or not np.isfinite(downside):
        return 0.0
    return float(returns.mean() / downside * np.sqrt(365.25 * 24.0))


def _overlaps(start: pd.Timestamp, end: pd.Timestamp, window_start: pd.Timestamp, window_end: pd.Timestamp) -> bool:
    return start <= window_end and end >= window_start


def _eligible_trades(trades: pd.DataFrame, test_start: pd.Timestamp, test_end: pd.Timestamp, purge_days: int, embargo_days: int) -> pd.DataFrame:
    if trades is None or trades.empty:
        return pd.DataFrame()
    t = trades.copy()
    t["entry_time"] = pd.to_datetime(t["entry_time"], utc=True)
    t["exit_time"] = pd.to_datetime(t["exit_time"], utc=True)
    purge_start = test_start - pd.Timedelta(days=purge_days)
    purge_end = test_end + pd.Timedelta(days=purge_days)
    embargo_start = test_end
    embargo_end = test_end + pd.Timedelta(days=embargo_days)
    keep = []
    for row in t.itertuples(index=False):
        overlaps_purge = _overlaps(row.entry_time, row.exit_time, purge_start, purge_end)
        overlaps_embargo = _overlaps(row.entry_time, row.exit_time, embargo_start, embargo_end)
        keep.append(not overlaps_purge and not overlaps_embargo)
    return t.loc[keep]


def run_cpcv_diagnostic(
    equity_curve: pd.DataFrame,
    trades: pd.DataFrame | None = None,
    fees: pd.DataFrame | None = None,
    n_blocks: int = 12,
    k: int = 2,
    purge_days: int = 10,
    embargo_days: int = 2,
) -> pd.DataFrame:
    df = equity_curve.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.set_index("timestamp")
    blocks = cpcv_blocks(df.index, n_blocks)
    rows = []
    for combo in combinations(range(n_blocks), k):
        test_index = blocks[combo[0]]
        for block_id in combo[1:]:
            test_index = test_index.append(blocks[block_id])
        test_index = test_index.sort_values()
        returns = df.loc[test_index, "hourly_return"].fillna(0.0)
        test_equity = (1.0 + returns).cumprod()
        vol = returns.std(ddof=1)
        flat = (not np.isfinite(vol)) or abs(float(vol)) < 1e-15
        sharpe = 0.0 if flat else float(returns.mean() / vol * np.sqrt(365.25 * 24.0))
        if flat:
            skewness = 0.0
            kurt = 0.0
        else:
            skewness = float(skew(returns)) if len(returns) > 2 else 0.0
            kurt = float(kurtosis(returns, fisher=False)) if len(returns) > 3 else 0.0
        eligible = _eligible_trades(trades, test_index.min(), test_index.max(), purge_days, embargo_days)
        fee_total = float(fees["fee"].sum()) if fees is not None and not fees.empty and "fee" in fees else 0.0
        pnl = float(eligible["net_pnl"].sum()) if not eligible.empty and "net_pnl" in eligible else 0.0
        rows.append(
            {
                "test_blocks": "-".join(map(str, combo)),
                "sharpe": sharpe,
                "sortino": _sortino(returns),
                "max_drawdown": max_drawdown(test_equity),
                "return_on_cost": pnl / fee_total if fee_total > 0 else None,
                "hit_rate": float((eligible["net_pnl"] > 0).mean()) if not eligible.empty else 0.0,
                "average_holding_period_hours": float(eligible["holding_period_hours"].mean()) if not eligible.empty else 0.0,
                "skewness": skewness,
                "kurtosis": kurt,
                "turnover": 0.0,
                "return": float((1 + returns).prod() - 1.0),
            }
        )
    return pd.DataFrame(rows)
