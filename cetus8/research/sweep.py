"""In-process parameter sweep over pairs and trading thresholds.

This is a research/diagnostic tool. It reuses one loaded clean frame per pair and
runs :func:`simulate_pair` across a grid, scoring each config by in-sample Sharpe
and by CPCV out-of-sample Sharpe (the MEGA_PLAN overfitting guard). It never
mutates the locked config on disk; it only edits the in-memory dict per combo.

Formation is the expensive step (ADF/Johansen in strict mode) and is independent
of the z-thresholds, so it is computed once per (pair, mode) and cached across the
z-grid.

Usage:
    python -m cetus8.research.sweep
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

PAIRS = ["P1", "P2", "P3", "P4", "P5", "P6", "P7"]
MODES = ["strict", "light", "always"]
ENTRY_Z = [2.0, 2.5]
EXIT_Z = [0.0, 0.5]
STOP_Z = [4.0, 6.0]  # 6.0 == effectively no adverse-z stop (z capped at 6)
SIDES = ["both"]


def _metrics(sim: dict) -> dict:
    eq_all = pd.DataFrame(sim["equity_rows"])
    trades = pd.DataFrame(sim["trades"])
    start = sim["start"]
    eq_all["timestamp"] = pd.to_datetime(eq_all["timestamp"], utc=True)
    eq = eq_all[eq_all["timestamp"] >= start].reset_index(drop=True)
    ret = eq["hourly_return"].fillna(0.0).astype(float)
    equity = eq["equity"].astype(float)
    total_return = float(equity.iloc[-1] / equity.iloc[0] - 1.0)
    years = len(ret) / HOURS_PER_YEAR
    ann_vol = float(ret.std(ddof=1) * math.sqrt(HOURS_PER_YEAR))
    # Sharpe from mean hourly return (robust to negative equity excursions)
    sharpe = float(ret.mean() / ret.std(ddof=1) * math.sqrt(HOURS_PER_YEAR)) if ret.std(ddof=1) > 0 else 0.0
    ann_return = float(ret.mean() * HOURS_PER_YEAR)
    dd = float((equity / equity.cummax() - 1.0).min())
    trade_count = int(len(trades))
    hit = float((trades["net_pnl"] > 0).mean()) if trade_count else 0.0
    fees = fees_from_trades(trades)
    fee_total = float(fees["fee"].sum()) if not fees.empty else 0.0
    net_pnl = float(equity.iloc[-1] - equity.iloc[0])
    roc = net_pnl / fee_total if fee_total > 0 else float("nan")
    cpcv_median = cpcv_p25 = float("nan")
    if trade_count >= 4 and ret.std(ddof=1) > 0:
        cpcv = run_cpcv_diagnostic(eq, trades=trades, fees=fees)
        if not cpcv.empty:
            cpcv_median = float(cpcv["sharpe"].median())
            cpcv_p25 = float(cpcv["sharpe"].quantile(0.25))
    return {
        "total_return": total_return,
        "annualized_return": ann_return,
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
    out = resolve_reports_dir() / "sweep_results.csv"
    frames = {p: _load_pair_frame(p, clean_dir) for p in PAIRS}
    rows: list[dict] = []
    n_combos = len(PAIRS) * len(MODES) * len(ENTRY_Z) * len(EXIT_Z) * len(STOP_Z) * len(SIDES)
    t0 = time.time()
    i = 0
    for pair, mode in itertools.product(PAIRS, MODES):
        fcache: dict = {}
        for ez, xz, sz, side in itertools.product(ENTRY_Z, EXIT_Z, STOP_Z, SIDES):
            i += 1
            cfg = load_config(CONFIG_PATH)
            cfg.data["trading"]["entry_z_abs"] = ez
            cfg.data["trading"]["exit_z_abs"] = xz
            cfg.data["trading"]["stop_z_abs"] = sz
            sim = simulate_pair(
                cfg, pair, frames[pair], formation_mode=mode, side_filter=side, formation_cache=fcache
            )
            m = _metrics(sim)
            rows.append({"pair": pair, "mode": mode, "entry_z": ez, "exit_z": xz, "stop_z": sz, "side": side, **m})
            elapsed = time.time() - t0
            print(
                f"[{i}/{n_combos}] {pair} {mode} e{ez} x{xz} s{sz} "
                f"-> sharpe={m['sharpe']:.2f} tot={m['total_return']*100:.1f}% n={m['trade_count']} "
                f"cpcv_med={m['cpcv_median_sharpe']:.2f} dd={m['max_drawdown']*100:.1f}% ({elapsed:.0f}s)",
                flush=True,
            )
            pd.DataFrame(rows).to_csv(out, index=False)
    df = pd.DataFrame(rows).sort_values("sharpe", ascending=False)
    df.to_csv(out, index=False)
    print("\nTOP 20 BY SHARPE:")
    cols = ["pair", "mode", "entry_z", "exit_z", "stop_z", "sharpe", "total_return", "trade_count", "max_drawdown", "cpcv_median_sharpe", "cpcv_p25_sharpe"]
    print(df[cols].head(20).to_string(index=False))


if __name__ == "__main__":
    main()
