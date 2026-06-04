from __future__ import annotations

import math

import numpy as np
import pandas as pd

from cetus8.constants import HOURS_PER_YEAR
from cetus8.diagnostics.drawdowns import drawdown_series, max_drawdown
from cetus8.diagnostics.psr_dsr import deflated_sharpe_ratio, probabilistic_sharpe_ratio


def _time_under_water_hours(equity: pd.Series) -> int:
    if equity.empty:
        return 0
    peaks = equity.cummax()
    underwater = equity < peaks
    if not underwater.any():
        return 0
    groups = (underwater != underwater.shift(fill_value=False)).cumsum()
    return int(underwater[underwater].groupby(groups).size().max())


def _corr_to_symbol(equity_curve: pd.DataFrame, clean: dict[str, pd.DataFrame], symbol: str) -> float | None:
    if symbol not in clean or equity_curve.empty:
        return None
    eq = equity_curve.copy()
    eq["timestamp"] = pd.to_datetime(eq["timestamp"], utc=True)
    strat = eq.set_index("timestamp")["hourly_return"].astype(float)
    price = clean[symbol]["mark_close"].astype(float)
    symbol_ret = np.log(price).diff()
    aligned = pd.concat([strat, symbol_ret], axis=1).dropna()
    if len(aligned) < 3:
        return None
    if aligned.iloc[:, 0].std(ddof=1) == 0.0 or aligned.iloc[:, 1].std(ddof=1) == 0.0:
        return None
    return float(aligned.iloc[:, 0].corr(aligned.iloc[:, 1]))


def compute_metrics(
    equity_curve: pd.DataFrame,
    trades: pd.DataFrame,
    fees: pd.DataFrame,
    clean: dict[str, pd.DataFrame] | None,
    config_sha256: str,
) -> dict:
    if equity_curve.empty:
        raise ValueError("equity curve is empty")
    eq = equity_curve["equity"].astype(float)
    ret = equity_curve["hourly_return"].fillna(0.0).astype(float)
    total_return = float(eq.iloc[-1] / eq.iloc[0] - 1.0)
    ann_return = float((1.0 + total_return) ** (HOURS_PER_YEAR / max(1, len(ret))) - 1.0)
    ann_vol = float(ret.std(ddof=1) * math.sqrt(HOURS_PER_YEAR))
    sharpe = ann_return / ann_vol if ann_vol > 0 else 0.0
    downside = ret[ret < 0].std(ddof=1)
    sortino = float(ret.mean() / downside * math.sqrt(HOURS_PER_YEAR)) if downside and np.isfinite(downside) else 0.0
    fee_total = float(fees["fee"].sum()) if not fees.empty and "fee" in fees else 0.0
    net_pnl = float(eq.iloc[-1] - eq.iloc[0])
    funding_pnl = float(trades["funding_pnl"].sum()) if not trades.empty and "funding_pnl" in trades else 0.0
    gross_trading_pnl = float(trades["gross_trading_pnl"].sum()) if not trades.empty and "gross_trading_pnl" in trades else 0.0
    gross_turnover_notional = float((2.0 * trades["gross_notional"]).sum()) if not trades.empty else 0.0
    avg_equity = float(eq.mean()) if len(eq) else 0.0
    years = max(len(ret) / HOURS_PER_YEAR, 1.0 / HOURS_PER_YEAR)
    wins = trades.loc[trades["net_pnl"] > 0, "net_pnl"] if not trades.empty else pd.Series(dtype=float)
    losses = trades.loc[trades["net_pnl"] < 0, "net_pnl"] if not trades.empty else pd.Series(dtype=float)
    pair_pnl = trades.groupby("pair_id")["net_pnl"].sum().to_dict() if not trades.empty else {}
    pair_hit_rate = trades.groupby("pair_id")["net_pnl"].apply(lambda s: float((s > 0).mean())).to_dict() if not trades.empty else {}
    pair_drawdown = {key: None for key in pair_pnl}
    pair_sharpe = {key: None for key in pair_pnl}
    btc_corr = _corr_to_symbol(equity_curve, clean or {}, "BTCUSDT")
    eth_corr = _corr_to_symbol(equity_curve, clean or {}, "ETHUSDT")
    return {
        "config_sha256": config_sha256,
        "total_return": total_return,
        "annualized_return": ann_return,
        "annualized_volatility": ann_vol,
        "annualized_sharpe": sharpe,
        "sortino": sortino,
        "psr_0": probabilistic_sharpe_ratio(ret),
        "dsr_trial_count_1": deflated_sharpe_ratio(ret, 1),
        "max_drawdown": max_drawdown(eq),
        "time_under_water": _time_under_water_hours(eq),
        "return_on_cost": net_pnl / fee_total if fee_total > 0 else None,
        "gross_turnover": gross_turnover_notional / avg_equity / years if avg_equity > 0 else 0.0,
        "net_turnover": gross_turnover_notional / avg_equity / years if avg_equity > 0 else 0.0,
        "hit_rate": float((trades["net_pnl"] > 0).mean()) if not trades.empty else 0.0,
        "average_win": float(wins.mean()) if len(wins) else 0.0,
        "average_loss": float(losses.mean()) if len(losses) else 0.0,
        "win_loss_ratio": float(abs(wins.mean() / losses.mean())) if len(wins) and len(losses) and losses.mean() != 0 else None,
        "average_holding_period_hours": float(trades["holding_period_hours"].mean()) if not trades.empty else 0.0,
        "median_holding_period_hours": float(trades["holding_period_hours"].median()) if not trades.empty else 0.0,
        "fee_pnl": -fee_total,
        "funding_pnl": funding_pnl,
        "gross_trading_pnl": gross_trading_pnl,
        "net_pnl": net_pnl,
        "btc_correlation": btc_corr,
        "eth_correlation": eth_corr,
        "pair_pnl": pair_pnl,
        "pair_sharpe": pair_sharpe,
        "pair_drawdown": pair_drawdown,
        "pair_hit_rate": pair_hit_rate,
        "regime_pnl": {},
        "pbo_applicable": False,
        "pbo_reason": "single locked strategy; no in-sample strategy selection",
    }
