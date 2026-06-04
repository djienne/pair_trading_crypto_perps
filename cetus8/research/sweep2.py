"""Stage-2 sweep: vary the deeper Kalman levers (z-window, delta) plus entry-z on
the most promising pairs. exit_z is fixed at 0.0 (hold to full mean reversion,
the lowest-turnover exit that stage-1 showed dominates) and stop_z high.

Scores by in-sample Sharpe and CPCV out-of-sample Sharpe (overfitting guard).

Usage:
    python -m cetus8.research.sweep2
"""
from __future__ import annotations

import itertools
import math
import time

import pandas as pd

from cetus8.config import load_config
from cetus8.constants import CONFIG_PATH, HOURS_PER_YEAR, resolve_clean_dir, resolve_reports_dir
from cetus8.diagnostics.cpcv import run_cpcv_diagnostic
from cetus8.research.pair_backtest import _load_pair_frame, fees_from_trades, simulate_pair

PAIRS = ["P2", "P4", "P5", "P6", "P7"]
MODES = ["light"]
Z_WINDOWS = [120, 168, 240, 336, 720]
DELTAS = [0.0001, 0.001, 0.01, 0.05]
ENTRY_Z = [2.0, 2.5, 3.0]
EXIT_Z = 0.0
STOP_Z = 4.0


def _metrics(sim: dict) -> dict:
    eq_all = pd.DataFrame(sim["equity_rows"])
    trades = pd.DataFrame(sim["trades"])
    start = sim["start"]
    eq_all["timestamp"] = pd.to_datetime(eq_all["timestamp"], utc=True)
    eq = eq_all[eq_all["timestamp"] >= start].reset_index(drop=True)
    ret = eq["hourly_return"].fillna(0.0).astype(float)
    equity = eq["equity"].astype(float)
    total_return = float(equity.iloc[-1] / equity.iloc[0] - 1.0)
    sd = ret.std(ddof=1)
    ann_vol = float(sd * math.sqrt(HOURS_PER_YEAR))
    sharpe = float(ret.mean() / sd * math.sqrt(HOURS_PER_YEAR)) if sd > 0 else 0.0
    dd = float((equity / equity.cummax() - 1.0).min())
    trade_count = int(len(trades))
    hit = float((trades["net_pnl"] > 0).mean()) if trade_count else 0.0
    fees = fees_from_trades(trades)
    fee_total = float(fees["fee"].sum()) if not fees.empty else 0.0
    net_pnl = float(equity.iloc[-1] - equity.iloc[0])
    roc = net_pnl / fee_total if fee_total > 0 else float("nan")
    cpcv_median = cpcv_p25 = float("nan")
    if trade_count >= 4 and sd > 0:
        cpcv = run_cpcv_diagnostic(eq, trades=trades, fees=fees)
        if not cpcv.empty:
            cpcv_median = float(cpcv["sharpe"].median())
            cpcv_p25 = float(cpcv["sharpe"].quantile(0.25))
    return {
        "total_return": total_return,
        "annualized_volatility": ann_vol,
        "sharpe": sharpe,
        "max_drawdown": dd,
        "trade_count": trade_count,
        "hit_rate": hit,
        "return_on_cost": roc,
        "cpcv_median_sharpe": cpcv_median,
        "cpcv_p25_sharpe": cpcv_p25,
    }


def main() -> None:
    clean_dir = resolve_clean_dir()
    out = resolve_reports_dir() / "sweep2_results.csv"
    frames = {p: _load_pair_frame(p, clean_dir) for p in PAIRS}
    rows: list[dict] = []
    n = len(PAIRS) * len(MODES) * len(Z_WINDOWS) * len(DELTAS) * len(ENTRY_Z)
    t0 = time.time()
    i = 0
    for pair, mode in itertools.product(PAIRS, MODES):
        fcache: dict = {}
        for zw, delta, ez in itertools.product(Z_WINDOWS, DELTAS, ENTRY_Z):
            i += 1
            cfg = load_config(CONFIG_PATH)
            cfg.data["trading"]["entry_z_abs"] = ez
            cfg.data["trading"]["exit_z_abs"] = EXIT_Z
            cfg.data["trading"]["stop_z_abs"] = STOP_Z
            cfg.data["kalman"]["z_window_hours"] = zw
            cfg.data["kalman"]["delta"] = delta
            sim = simulate_pair(cfg, pair, frames[pair], formation_mode=mode, side_filter="both", formation_cache=fcache)
            m = _metrics(sim)
            rows.append({"pair": pair, "mode": mode, "z_window": zw, "delta": delta, "entry_z": ez, **m})
            el = time.time() - t0
            print(
                f"[{i}/{n}] {pair} {mode} zw{zw} d{delta} e{ez} -> sharpe={m['sharpe']:.2f} "
                f"tot={m['total_return']*100:.1f}% n={m['trade_count']} cpcv={m['cpcv_median_sharpe']:.2f}/"
                f"{m['cpcv_p25_sharpe']:.2f} dd={m['max_drawdown']*100:.1f}% ({el:.0f}s)",
                flush=True,
            )
            pd.DataFrame(rows).to_csv(out, index=False)
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    print("\nTOP 25 BY SHARPE (trade_count>=20):")
    cols = ["pair", "z_window", "delta", "entry_z", "sharpe", "total_return", "trade_count", "max_drawdown", "cpcv_median_sharpe", "cpcv_p25_sharpe"]
    top = df[df["trade_count"] >= 20].sort_values("sharpe", ascending=False)
    print(top[cols].head(25).to_string(index=False))


if __name__ == "__main__":
    main()
