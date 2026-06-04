"""Scan all C(12,2)=66 symbol pairs from the available clean data for a robust,
profitable single-pair config.

The locked config's 8 pairs are weak (several never pass the cointegration
formation). The strategy's premise is to *find* cointegrated pairs, so this scan
applies the same honest formation (light: beta-range / half-life / beta-stability
/ vol-to-cost, no bookTicker which we lack) and the lowest-turnover exit (z->0)
that earlier sweeps showed dominates, across every symbol pair and both
orientations.

Scoring emphasises out-of-sample robustness: CPCV median/p25 Sharpe and per-year
consistency, not just in-sample Sharpe. Diagnostic/research only; never mutates
the locked config on disk.

Usage:
    python -m cetus8.research.scan_all_pairs
"""
from __future__ import annotations

import itertools
import math
import sys
import time

import numpy as np
import pandas as pd

from cetus8.config import load_config
from cetus8.constants import CONFIG_PATH, HOURS_PER_YEAR, resolve_clean_dir, resolve_reports_dir
from cetus8.diagnostics.cpcv import run_cpcv_diagnostic
from cetus8.research.pair_backtest import fees_from_trades, simulate_pair

SYMBOLS = [
    "BTCUSDT", "ETHUSDT", "LTCUSDT", "BCHUSDT", "XRPUSDT", "XLMUSDT",
    "ETCUSDT", "BNBUSDT", "ADAUSDT", "DOTUSDT", "SOLUSDT", "AVAXUSDT",
]
PAIR_COLS = [
    "trade_open", "trade_volume_quote", "mark_close", "funding_rate",
    "is_funding_timestamp", "valid_for_signal", "valid_for_execution",
    "valid_for_formation_price",
]
ENTRY_Z = [2.0, 2.5]
EXIT_Z = 0.0
STOP_Z = 4.0
Z_WINDOW = 168
MODE = sys.argv[1] if len(sys.argv) > 1 else "light"


def _load_symbol(clean_dir, symbol):
    df = pd.read_parquet(clean_dir / f"{symbol}_1h.parquet")
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df.set_index("timestamp").sort_index()[PAIR_COLS]


def _pair_frame(fa, fb):
    return fa.add_suffix("_a").join(fb.add_suffix("_b"), how="inner")


def _yearly_pnl(trades: pd.DataFrame) -> dict:
    if trades.empty:
        return {}
    t = trades.copy()
    t["entry_time"] = pd.to_datetime(t["entry_time"], utc=True)
    t["year"] = t["entry_time"].dt.year
    return t.groupby("year")["net_pnl"].sum().to_dict()


def _metrics(sim: dict) -> dict:
    eq_all = pd.DataFrame(sim["equity_rows"])
    trades = pd.DataFrame(sim["trades"])
    start = sim["start"]
    eq_all["timestamp"] = pd.to_datetime(eq_all["timestamp"], utc=True)
    eq = eq_all[eq_all["timestamp"] >= start].reset_index(drop=True)
    ret = eq["hourly_return"].fillna(0.0).astype(float)
    equity = eq["equity"].astype(float)
    if not np.isfinite(equity.to_numpy()).all():
        return {"sharpe": float("nan"), "trade_count": int(len(trades))}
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
    yearly = _yearly_pnl(trades)
    positive_years = int(sum(1 for v in yearly.values() if v > 0))
    n_years = len(yearly)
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
        "positive_years": positive_years,
        "n_years": n_years,
    }


def main() -> None:
    clean_dir = resolve_clean_dir()
    out = resolve_reports_dir() / f"scan_all_pairs_{MODE}.csv"
    print(f"mode={MODE} z_window={Z_WINDOW} exit_z={EXIT_Z} stop_z={STOP_Z}", flush=True)
    frames = {s: _load_symbol(clean_dir, s) for s in SYMBOLS}
    rows: list[dict] = []
    combos = list(itertools.combinations(SYMBOLS, 2))
    # both orientations (A/B and B/A) since the spread/beta is asymmetric
    oriented = [(a, b) for a, b in combos] + [(b, a) for a, b in combos]
    n = len(oriented) * len(ENTRY_Z)
    t0 = time.time()
    i = 0
    for a, b in oriented:
        frame = _pair_frame(frames[a], frames[b])
        fcache: dict = {}
        for ez in ENTRY_Z:
            i += 1
            cfg = load_config(CONFIG_PATH)
            cfg.data["trading"]["entry_z_abs"] = ez
            cfg.data["trading"]["exit_z_abs"] = EXIT_Z
            cfg.data["trading"]["stop_z_abs"] = STOP_Z
            cfg.data["kalman"]["z_window_hours"] = Z_WINDOW
            sim = simulate_pair(cfg, f"{a}-{b}", frame, formation_mode=MODE, side_filter="both", formation_cache=fcache)
            m = _metrics(sim)
            rows.append({"a": a, "b": b, "entry_z": ez, **m})
            if i % 10 == 0 or m.get("sharpe", 0) and m["sharpe"] > 0.8:
                el = time.time() - t0
                print(
                    f"[{i}/{n}] {a}/{b} e{ez} -> sharpe={m.get('sharpe', float('nan')):.2f} "
                    f"tot={m.get('total_return', float('nan'))*100:.1f}% n={m.get('trade_count', 0)} "
                    f"cpcv={m.get('cpcv_median_sharpe', float('nan')):.2f}/{m.get('cpcv_p25_sharpe', float('nan')):.2f} "
                    f"yrs={m.get('positive_years', 0)}/{m.get('n_years', 0)} ({el:.0f}s)",
                    flush=True,
                )
            pd.DataFrame(rows).to_csv(out, index=False)
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    print("\n=== TOP 25 BY CPCV MEDIAN SHARPE (n>=30, sharpe>0) ===")
    cols = ["a", "b", "entry_z", "sharpe", "total_return", "trade_count", "max_drawdown", "cpcv_median_sharpe", "cpcv_p25_sharpe", "positive_years", "n_years"]
    filt = df[(df["trade_count"] >= 30) & (df["sharpe"] > 0)].sort_values("cpcv_median_sharpe", ascending=False)
    print(filt[cols].head(25).to_string(index=False))
    print("\n=== TOP 20 BY IN-SAMPLE SHARPE (n>=30) ===")
    filt2 = df[df["trade_count"] >= 30].sort_values("sharpe", ascending=False)
    print(filt2[cols].head(20).to_string(index=False))


if __name__ == "__main__":
    main()
