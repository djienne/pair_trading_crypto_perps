"""Focused tune of a single locked pair in a chosen formation mode.

Usage:
    python -m cetus8.research.tune_pair P3 medium
"""
from __future__ import annotations

import itertools
import math
import sys
import time

import pandas as pd

from cetus8.config import load_config
from cetus8.constants import CONFIG_PATH, HOURS_PER_YEAR, resolve_clean_dir, resolve_reports_dir
from cetus8.diagnostics.cpcv import run_cpcv_diagnostic
from cetus8.research.pair_backtest import _load_pair_frame, fees_from_trades, simulate_pair

ENTRY_Z = [2.0, 2.25, 2.5, 3.0]
Z_WINDOW = [120, 168, 240, 336, 720]
EXIT_Z = [0.0, 0.25]
STOP_Z = [4.0]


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
    sharpe = float(ret.mean() / sd * math.sqrt(HOURS_PER_YEAR)) if sd > 0 else 0.0
    dd = float((equity / equity.cummax() - 1.0).min())
    trades_n = int(len(trades))
    hit = float((trades["net_pnl"] > 0).mean()) if trades_n else 0.0
    fees = fees_from_trades(trades)
    fee_total = float(fees["fee"].sum()) if not fees.empty else 0.0
    roc = float(equity.iloc[-1] - equity.iloc[0]) / fee_total if fee_total > 0 else float("nan")
    cpcv_med = cpcv_p25 = float("nan")
    if trades_n >= 4 and sd > 0:
        cpcv = run_cpcv_diagnostic(eq, trades=trades, fees=fees)
        if not cpcv.empty:
            cpcv_med = float(cpcv["sharpe"].median())
            cpcv_p25 = float(cpcv["sharpe"].quantile(0.25))
    if trades_n:
        t = trades.copy()
        t["entry_time"] = pd.to_datetime(t["entry_time"], utc=True)
        yearly = t.groupby(t["entry_time"].dt.year)["net_pnl"].sum()
        pos_years = int((yearly > 0).sum())
        n_years = int(len(yearly))
    else:
        pos_years = n_years = 0
    return {
        "sharpe": sharpe, "total_return": total_return, "max_drawdown": dd,
        "trade_count": trades_n, "hit_rate": hit, "return_on_cost": roc,
        "cpcv_median_sharpe": cpcv_med, "cpcv_p25_sharpe": cpcv_p25,
        "positive_years": pos_years, "n_years": n_years,
    }


def main() -> None:
    pair = sys.argv[1] if len(sys.argv) > 1 else "P3"
    mode = sys.argv[2] if len(sys.argv) > 2 else "medium"
    clean_dir = resolve_clean_dir()
    frame = _load_pair_frame(pair, clean_dir)
    out = resolve_reports_dir() / f"tune_{pair}_{mode}.csv"
    rows = []
    fcache: dict = {}
    combos = list(itertools.product(ENTRY_Z, Z_WINDOW, EXIT_Z, STOP_Z))
    t0 = time.time()
    for i, (ez, zw, xz, sz) in enumerate(combos, 1):
        cfg = load_config(CONFIG_PATH)
        cfg.data["trading"]["entry_z_abs"] = ez
        cfg.data["trading"]["exit_z_abs"] = xz
        cfg.data["trading"]["stop_z_abs"] = sz
        cfg.data["kalman"]["z_window_hours"] = zw
        sim = simulate_pair(cfg, pair, frame, formation_mode=mode, side_filter="both", formation_cache=fcache)
        m = _metrics(sim)
        rows.append({"pair": pair, "mode": mode, "entry_z": ez, "z_window": zw, "exit_z": xz, "stop_z": sz, **m})
        print(
            f"[{i}/{len(combos)}] e{ez} zw{zw} x{xz} s{sz} -> sharpe={m['sharpe']:.2f} "
            f"tot={m['total_return']*100:.1f}% n={m['trade_count']} cpcv={m['cpcv_median_sharpe']:.2f}/"
            f"{m['cpcv_p25_sharpe']:.2f} yrs={m['positive_years']}/{m['n_years']} dd={m['max_drawdown']*100:.1f}% "
            f"({time.time()-t0:.0f}s)",
            flush=True,
        )
        pd.DataFrame(rows).to_csv(out, index=False)
    df = pd.DataFrame(rows)
    print("\n=== sorted by cpcv_median then sharpe ===")
    cols = ["entry_z", "z_window", "exit_z", "sharpe", "total_return", "trade_count", "max_drawdown", "cpcv_median_sharpe", "cpcv_p25_sharpe", "positive_years", "n_years"]
    print(df.sort_values(["cpcv_median_sharpe", "sharpe"], ascending=False)[cols].to_string(index=False))


if __name__ == "__main__":
    main()
