from __future__ import annotations

import pandas as pd


def pair_attribution(trades: pd.DataFrame) -> pd.DataFrame:
    if trades.empty:
        return pd.DataFrame(columns=["pair_id", "pair_pnl", "pair_hit_rate", "average_holding_period_hours", "costs"])
    grouped = trades.groupby("pair_id")
    return grouped.agg(
        pair_pnl=("net_pnl", "sum"),
        pair_hit_rate=("net_pnl", lambda s: float((s > 0).mean())),
        average_holding_period_hours=("holding_period_hours", "mean"),
        costs=("entry_fee", "sum"),
    ).reset_index()


def regime_attribution(equity_curve: pd.DataFrame) -> pd.DataFrame:
    if equity_curve.empty:
        return pd.DataFrame(columns=["regime", "pnl", "mean_return", "hours"])
    df = equity_curve.copy()
    ret = df["hourly_return"].fillna(0.0).astype(float)
    pnl_delta = df["equity"].astype(float).diff().fillna(0.0)
    vol = ret.rolling(24 * 30, min_periods=24).std()
    median_vol = vol.median()
    regimes = {
        "high_volatility": vol >= median_vol,
        "low_volatility": vol < median_vol,
        "bull": ret.rolling(24 * 30, min_periods=24).mean() >= 0,
        "bear": ret.rolling(24 * 30, min_periods=24).mean() < 0,
        "high_funding": pd.Series(False, index=df.index),
        "low_funding": pd.Series(False, index=df.index),
    }
    rows = []
    for name, mask in regimes.items():
        valid_mask = mask.fillna(False)
        subset = df.loc[valid_mask]
        rows.append(
            {
                "regime": name,
                "pnl": float(pnl_delta.loc[valid_mask].sum()) if len(subset) else 0.0,
                "mean_return": float(subset["hourly_return"].mean()) if len(subset) else 0.0,
                "hours": int(len(subset)),
            }
        )
    return pd.DataFrame(rows)
