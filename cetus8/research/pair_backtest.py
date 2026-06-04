from __future__ import annotations

import json
import math
import shutil
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from cetus8.backtest.accounting import leg_mark_pnl
from cetus8.backtest.funding import funding_cashflow
from cetus8.backtest.trade_lifecycle import time_stop_hours
from cetus8.config import LockedConfig
from cetus8.constants import (
    EXPECTED_PAIRS,
    STARTING_CAPITAL,
    raw_data_dir,
    resolve_clean_dir,
    resolve_raw_dir,
    resolve_reports_dir,
)
from cetus8.data.download import ARCHIVE_TYPES, BASE_ARCHIVE, _download_url, _verify_checksum, month_range
from cetus8.data.normalize import normalize_symbol
from cetus8.data.raw_manifest import RawFileRecord, file_sha256, write_manifest, zip_row_count
from cetus8.diagnostics.cpcv import run_cpcv_diagnostic
from cetus8.diagnostics.synthetic_ou import synthetic_ou_from_spreads, synthetic_ou_kwargs_from_config
from cetus8.strategy.cointegration import adf_pvalue, ar1_half_life, daily_residual_change_std, johansen_rank_one, ols_alpha_beta
from cetus8.strategy.kalman import KalmanSpread
from cetus8.strategy.signals import entry_side, exit_reason_for_z
from cetus8.strategy.sizing import gross_notional, leg_notionals, unit_daily_sigma


ESSENTIAL_TYPES = ("trade_klines", "mark_klines", "funding_rate")


def download_essential_pair_archives(
    config: LockedConfig,
    pair_id: str,
    raw_dir: Path | None = None,
    start: pd.Timestamp | None = None,
    end: pd.Timestamp | None = None,
) -> None:
    raw_dir = resolve_raw_dir(raw_dir)
    spec = EXPECTED_PAIRS[pair_id]
    start = start or config.ts("calendar", "data_start")
    end = end or config.ts("calendar", "terminal_liquidation_time")
    records: list[RawFileRecord] = []
    for symbol in [spec["A"], spec["B"]]:
        for data_type in ESSENTIAL_TYPES:
            template, _ = ARCHIVE_TYPES[data_type]
            for ym in month_range(start, end):
                rel = template.format(symbol=symbol, ym=ym)
                url = f"{BASE_ARCHIVE}/{rel}"
                dest = raw_dir / data_type / symbol / Path(rel).name
                ok = _download_url(url, dest)
                if not ok:
                    continue
                checksum_path = Path(f"{dest}.CHECKSUM")
                _download_url(f"{url}.CHECKSUM", checksum_path)
                _verify_checksum(dest, checksum_path)
                records.append(
                    RawFileRecord(
                        source=url,
                        symbol=symbol,
                        data_type=data_type,
                        start_ts=f"{ym}-01 00:00:00+00:00",
                        end_ts="",
                        downloaded_at=pd.Timestamp.utcnow().isoformat(),
                        file_size_bytes=dest.stat().st_size,
                        sha256=file_sha256(dest),
                        row_count=zip_row_count(dest),
                        path=str(dest),
                    )
                )
    if records:
        write_manifest(records, raw_dir)



def normalize_pair(
    config: LockedConfig,
    pair_id: str,
    raw_dir: Path | None = None,
    clean_dir: Path | None = None,
) -> None:
    raw_dir = resolve_raw_dir(raw_dir)
    clean_dir = resolve_clean_dir(clean_dir)
    spec = EXPECTED_PAIRS[pair_id]
    normalize_symbol(config, spec["A"], raw_dir=raw_dir, clean_dir=clean_dir)
    normalize_symbol(config, spec["B"], raw_dir=raw_dir, clean_dir=clean_dir)


def _load_pair_frame(pair_id: str, clean_dir: Path) -> pd.DataFrame:
    spec = EXPECTED_PAIRS[pair_id]
    a = pd.read_parquet(clean_dir / f"{spec['A']}_1h.parquet")
    b = pd.read_parquet(clean_dir / f"{spec['B']}_1h.parquet")
    a["timestamp"] = pd.to_datetime(a["timestamp"], utc=True)
    b["timestamp"] = pd.to_datetime(b["timestamp"], utc=True)
    a = a.set_index("timestamp").sort_index()
    b = b.set_index("timestamp").sort_index()
    cols = [
        "trade_open",
        "trade_volume_quote",
        "mark_close",
        "funding_rate",
        "is_funding_timestamp",
        "valid_for_signal",
        "valid_for_execution",
        "valid_for_formation_price",
    ]
    df = a[cols].add_suffix("_a").join(b[cols].add_suffix("_b"), how="inner")
    return df


def _formation(df: pd.DataFrame, ts: pd.Timestamp, config: LockedConfig, mode: str = "strict") -> dict | None:
    fcfg = config.data["formation"]
    end = ts - pd.Timedelta(hours=1)
    start = ts - pd.Timedelta(days=int(fcfg["window_days"]))
    window = df.loc[(df.index >= start) & (df.index <= end)]
    if len(window) < int(fcfg["window_days"]) * 24:
        return None
    if not (window["valid_for_formation_price_a"].all() and window["valid_for_formation_price_b"].all()):
        return None
    y = np.log(window["mark_close_a"].to_numpy(dtype=float))
    x = np.log(window["mark_close_b"].to_numpy(dtype=float))
    if not (np.isfinite(y).all() and np.isfinite(x).all()):
        return None
    alpha, beta, residuals = ols_alpha_beta(y, x)
    if mode == "always":
        rho, half_life = ar1_half_life(residuals)
        if not math.isfinite(half_life):
            half_life = 48.0
        return {
            "alpha": alpha,
            "beta": beta,
            "residual_variance": float(np.var(residuals, ddof=1)),
            "half_life": float(np.clip(half_life, 12.0, 120.0)),
            "adf_pvalue": None,
            "johansen_rank_one": None,
            "vol_to_cost": None,
        }
    if not (float(fcfg["beta_min"]) <= beta <= float(fcfg["beta_max"])):
        return None
    rho, half_life = ar1_half_life(residuals)
    if not (math.isfinite(half_life) and float(fcfg["half_life_min_hours"]) <= half_life <= float(fcfg["half_life_max_hours"])):
        return None
    if mode == "medium":
        # Cointegration-gated but higher-frequency: keep the ADF stationarity test
        # and beta/half-life ranges, but drop the over-tight beta-stability and
        # vol-to-cost filters that starve trade count in trending crypto.
        pvalue = adf_pvalue(residuals, int(fcfg["adf_lags"]), str(fcfg["adf_regression"]))
        if pvalue > 0.10:
            return None
        return {
            "alpha": alpha,
            "beta": beta,
            "residual_variance": float(np.var(residuals, ddof=1)),
            "half_life": half_life,
            "adf_pvalue": pvalue,
            "johansen_rank_one": None,
            "vol_to_cost": None,
        }
    y90 = y[-90 * 24 :]
    x90 = x[-90 * 24 :]
    _, beta90, _ = ols_alpha_beta(y90, x90)
    ratio = beta90 / beta
    if not (float(fcfg["beta_stability_ratio_min"]) <= ratio <= float(fcfg["beta_stability_ratio_max"])):
        return None
    residual_series = pd.Series(residuals, index=window.index[-len(residuals) :])
    vol_to_cost = daily_residual_change_std(residual_series) / 0.004
    if not (math.isfinite(vol_to_cost) and vol_to_cost >= float(fcfg["spread_vol_to_cost_min"])):
        return None
    pvalue = None
    johansen = None
    if mode == "strict":
        pvalue = adf_pvalue(residuals, int(fcfg["adf_lags"]), str(fcfg["adf_regression"]))
        if pvalue > float(fcfg["holm_alpha"]):
            return None
        johansen = johansen_rank_one(y, x, int(fcfg["johansen_det_order"]), int(fcfg["johansen_k_ar_diff"]))
        if not johansen:
            return None
    return {
        "alpha": alpha,
        "beta": beta,
        "residual_variance": float(np.var(residuals, ddof=1)),
        "half_life": half_life,
        "adf_pvalue": pvalue,
        "johansen_rank_one": johansen,
        "vol_to_cost": vol_to_cost,
    }


def _new_trade(
    trade_id: int,
    pair_id: str,
    side: str,
    signal_time: pd.Timestamp,
    entry_time: pd.Timestamp,
    row: pd.Series,
    equity: float,
    beta: float,
    gross: float,
    half_life: float,
    config: LockedConfig,
) -> dict:
    n_a, n_b = leg_notionals(gross, abs(beta))
    if side == "long_spread":
        side_a, side_b = 1, -1
    else:
        side_a, side_b = -1, 1
    fee_bps = float(config.data["costs"]["fee_and_slippage_bps_per_leg_per_execution"])
    fee = gross * fee_bps / 10000.0
    return {
        "trade_id": trade_id,
        "pair_id": pair_id,
        "side": side,
        "signal_time": signal_time,
        "entry_time": entry_time,
        "entry_equity": equity,
        "beta": beta,
        "gross_notional": gross,
        "side_a": side_a,
        "side_b": side_b,
        "qty_a": n_a / float(row["trade_open_a"]),
        "qty_b": n_b / float(row["trade_open_b"]),
        "entry_price_a": float(row["trade_open_a"]),
        "entry_price_b": float(row["trade_open_b"]),
        "entry_notional_a": n_a,
        "entry_notional_b": n_b,
        "entry_fee": fee,
        "exit_fee": 0.0,
        "funding_pnl": 0.0,
        "gross_trading_pnl": 0.0,
        "net_pnl": -fee,
        "half_life": half_life,
        "time_stop_hours": time_stop_hours(
            half_life,
            int(config.data["trading"]["min_time_stop_hours"]),
            int(config.data["trading"]["max_time_stop_hours"]),
            float(config.data["trading"]["time_stop_half_life_multiplier"]),
        ),
    }


def _open_mark_pnl(trade: dict, row: pd.Series) -> float:
    pnl_a = leg_mark_pnl(trade["side_a"], trade["qty_a"], trade["entry_price_a"], float(row["mark_close_a"]))
    pnl_b = leg_mark_pnl(trade["side_b"], trade["qty_b"], trade["entry_price_b"], float(row["mark_close_b"]))
    return pnl_a + pnl_b


def _close_trade(trade: dict, ts: pd.Timestamp, row: pd.Series, reason: str, config: LockedConfig) -> dict:
    pnl_a = leg_mark_pnl(trade["side_a"], trade["qty_a"], trade["entry_price_a"], float(row["trade_open_a"]))
    pnl_b = leg_mark_pnl(trade["side_b"], trade["qty_b"], trade["entry_price_b"], float(row["trade_open_b"]))
    gross = pnl_a + pnl_b
    exit_notional = abs(trade["qty_a"] * float(row["trade_open_a"])) + abs(trade["qty_b"] * float(row["trade_open_b"]))
    fee = exit_notional * float(config.data["costs"]["fee_and_slippage_bps_per_leg_per_execution"]) / 10000.0
    out = dict(trade)
    out["exit_time"] = ts
    out["exit_reason"] = reason
    out["exit_fee"] = fee
    out["gross_trading_pnl"] = gross
    out["net_pnl"] = gross + out["funding_pnl"] - out["entry_fee"] - fee
    out["holding_period_hours"] = int((ts - out["entry_time"]).total_seconds() // 3600)
    return out


def simulate_pair(
    config: LockedConfig,
    pair_id: str,
    df: pd.DataFrame,
    formation_mode: str = "strict",
    side_filter: str = "both",
    allowed_entry_hours: set[int] | None = None,
    formation_cache: dict | None = None,
) -> dict:
    """Run the event-driven hourly loop for a single pair.

    ``df`` is the full pair frame returned by :func:`_load_pair_frame`. This is
    the reusable simulation core: it performs no file I/O so callers (the focused
    CLI run and parameter sweeps) can share one loaded frame across many configs.
    Returns the raw row lists plus the trading window boundaries.

    ``formation_cache`` optionally memoises the (expensive) formation decision per
    Monday timestamp. Formation depends only on (pair, date, formation thresholds,
    mode) and is independent of the z-score trading thresholds, so a sweep over
    z-thresholds can compute formation once and reuse it. Pass an empty dict to
    have this call populate it for reuse by later calls with the same mode.
    """
    if formation_mode not in {"strict", "medium", "light", "always"}:
        raise ValueError("formation_mode must be strict, medium, light, or always")
    if side_filter not in {"both", "long_spread", "short_spread"}:
        raise ValueError("side_filter must be both, long_spread, or short_spread")
    start = config.ts("calendar", "trading_start")
    end = config.ts("calendar", "trading_end")
    no_entry_after = config.ts("calendar", "no_new_entries_after")
    df = df.loc[(df.index >= config.ts("calendar", "data_start")) & (df.index <= end)].copy()

    cash = STARTING_CAPITAL
    equity = STARTING_CAPITAL
    open_trade: dict | None = None
    pending: dict | None = None
    selected: dict | None = None
    kalman: KalmanSpread | None = None
    latest_z: dict | None = None
    cooldown_until: pd.Timestamp | None = None
    trades: list[dict] = []
    equity_rows: list[dict] = []
    formation_rows: list[dict] = []
    orders: list[dict] = []
    spread_rows: list[dict] = []
    trade_id = 1

    for ts, row in df.iterrows():
        if open_trade is not None:
            if bool(row["is_funding_timestamp_a"]):
                cf = funding_cashflow(open_trade["side_a"], float(row["funding_rate_a"]), open_trade["qty_a"], float(row["mark_close_a"]))
                open_trade["funding_pnl"] += cf
                cash += cf
            if bool(row["is_funding_timestamp_b"]):
                cf = funding_cashflow(open_trade["side_b"], float(row["funding_rate_b"]), open_trade["qty_b"], float(row["mark_close_b"]))
                open_trade["funding_pnl"] += cf
                cash += cf

        if pending is not None and pending["execute_time"] == ts:
            if pending["type"] == "open":
                if bool(row["valid_for_execution_a"]) and bool(row["valid_for_execution_b"]):
                    open_trade = _new_trade(
                        trade_id,
                        pair_id,
                        pending["side"],
                        pending["signal_time"],
                        ts,
                        row,
                        equity,
                        pending["beta"],
                        pending["gross"],
                        float(selected["half_life"]),
                        config,
                    )
                    trade_id += 1
                    cash -= open_trade["entry_fee"]
                    orders.append({**pending, "status": "filled", "trade_id": open_trade["trade_id"]})
            elif pending["type"] == "close" and open_trade is not None:
                if bool(row["valid_for_execution_a"]) and bool(row["valid_for_execution_b"]):
                    closed = _close_trade(open_trade, ts, row, pending["reason"], config)
                    cash += closed["gross_trading_pnl"] - closed["exit_fee"]
                    trades.append(closed)
                    orders.append({**pending, "status": "filled", "trade_id": closed["trade_id"]})
                    cooldown_until = ts + pd.Timedelta(hours=int(config.data["trading"]["cooldown_hours"]))
                    open_trade = None
            pending = None

        open_pnl = _open_mark_pnl(open_trade, row) if open_trade is not None else 0.0
        equity = cash + open_pnl

        if ts >= start and ts.weekday() == 0 and ts.hour == 0:
            if formation_cache is not None and ts in formation_cache:
                new_selected = formation_cache[ts]
            else:
                new_selected = _formation(df, ts, config, mode=formation_mode)
                if formation_cache is not None:
                    formation_cache[ts] = new_selected
            formation_rows.append({"timestamp": ts, "selected": new_selected is not None, **(new_selected or {})})
            selected = new_selected
            if selected is not None:
                if kalman is None:
                    kalman = KalmanSpread(
                        beta=float(selected["beta"]),
                        alpha=float(selected["alpha"]),
                        residual_variance=float(selected["residual_variance"]),
                        delta=float(config.data["kalman"]["delta"]),
                        p0_diagonal=float(config.data["kalman"]["p0_diagonal"]),
                        z_window=int(config.data["kalman"]["z_window_hours"]),
                        z_cap_abs=float(config.data["kalman"]["z_cap_abs"]),
                    )
                else:
                    kalman.residual_variance = float(selected["residual_variance"])
            elif open_trade is not None and pending is None:
                pending = {"type": "close", "signal_time": ts, "execute_time": ts + pd.Timedelta(hours=1), "reason": "weekly_invalidation"}

        if selected is not None and kalman is not None and bool(row["valid_for_signal_a"]) and bool(row["valid_for_signal_b"]):
            latest_z = kalman.update(math.log(float(row["mark_close_a"])), math.log(float(row["mark_close_b"])))
            spread_rows.append(
                {
                    "timestamp": ts,
                    "spread": latest_z["spread"],
                    "z_uncapped": latest_z["z_uncapped"],
                    "z_signal": latest_z["z_signal"],
                    "beta": latest_z["beta"],
                    "alpha": latest_z["alpha"],
                    "selected": True,
                    "open_trade": open_trade is not None,
                }
            )

        if open_trade is not None and pending is None and latest_z is not None:
            reason = exit_reason_for_z(
                open_trade["side"],
                latest_z["z_signal"],
                float(config.data["trading"]["exit_z_abs"]),
                float(config.data["trading"]["stop_z_abs"]),
            )
            current_net = _open_mark_pnl(open_trade, row) + open_trade["funding_pnl"] - open_trade["entry_fee"]
            if current_net <= -float(config.data["trading"]["pair_loss_stop_equity_fraction"]) * open_trade["entry_equity"]:
                reason = reason or "pair_loss_stop"
            age = int((ts - open_trade["entry_time"]).total_seconds() // 3600)
            if age >= open_trade["time_stop_hours"]:
                reason = reason or "time_stop"
            if reason is not None:
                pending = {"type": "close", "signal_time": ts, "execute_time": ts + pd.Timedelta(hours=1), "reason": reason}

        if (
            selected is not None
            and open_trade is None
            and pending is None
            and latest_z is not None
            and ts <= no_entry_after
            and (cooldown_until is None or ts >= cooldown_until)
            and (allowed_entry_hours is None or ts.hour in allowed_entry_hours)
        ):
            side = entry_side(latest_z["z_signal"], float(config.data["trading"]["entry_z_abs"]))
            if side is not None and side_filter != "both" and side != side_filter:
                side = None
            if side is not None:
                sigma = unit_daily_sigma(
                    df.loc[:ts, "mark_close_a"],
                    df.loc[:ts, "mark_close_b"],
                    abs(float(latest_z["beta"])),
                    int(config.data["sizing"]["lookback_days"]),
                )
                gross = gross_notional(equity, sigma, config.data["sizing"])
                if gross is not None:
                    pending = {
                        "type": "open",
                        "signal_time": ts,
                        "execute_time": ts + pd.Timedelta(hours=1),
                        "side": side,
                        "beta": float(latest_z["beta"]),
                        "gross": gross,
                        "z_signal": latest_z["z_signal"],
                    }

        equity_rows.append(
            {
                "timestamp": ts,
                "cash": cash,
                "equity": equity,
                "hourly_return": 0.0 if not equity_rows else equity / equity_rows[-1]["equity"] - 1.0,
                "z_signal": None if latest_z is None else latest_z["z_signal"],
            }
        )

    if open_trade is not None:
        last_ts = df.index[-1]
        closed = _close_trade(open_trade, last_ts, df.iloc[-1], "terminal_liquidation", config)
        trades.append(closed)

    return {
        "equity_rows": equity_rows,
        "trades": trades,
        "formation_rows": formation_rows,
        "orders": orders,
        "spread_rows": spread_rows,
        "start": start,
        "end": end,
    }


def run_pair_backtest(
    config: LockedConfig,
    pair_id: str,
    clean_dir: Path | None = None,
    out_dir: Path | None = None,
    formation_mode: str = "strict",
    side_filter: str = "both",
    allowed_entry_hours: set[int] | None = None,
) -> Path:
    clean_dir = resolve_clean_dir(clean_dir)
    out_dir = resolve_reports_dir(out_dir)
    spec = EXPECTED_PAIRS[pair_id]
    df = _load_pair_frame(pair_id, clean_dir)
    sim = simulate_pair(
        config,
        pair_id,
        df,
        formation_mode=formation_mode,
        side_filter=side_filter,
        allowed_entry_hours=allowed_entry_hours,
    )
    equity_rows = sim["equity_rows"]
    trades = sim["trades"]
    formation_rows = sim["formation_rows"]
    orders = sim["orders"]
    spread_rows = sim["spread_rows"]
    start = sim["start"]

    run_dir = out_dir / f"pair_{pair_id}_{spec['A']}_{spec['B']}_{pd.Timestamp.utcnow().strftime('%Y%m%dT%H%M%SZ')}"
    run_dir.mkdir(parents=True, exist_ok=False)
    _write_run_snapshots(run_dir, config, pair_id, clean_dir)
    eq = pd.DataFrame(equity_rows)
    tr = pd.DataFrame(trades)
    formations = pd.DataFrame(formation_rows)
    ords = pd.DataFrame(orders)
    spreads = pd.DataFrame(spread_rows)
    fees = fees_from_trades(tr)
    funding = funding_from_trades(tr)
    eq.to_csv(run_dir / "equity_curve.csv", index=False)
    tr.to_csv(run_dir / "trades.csv", index=False)
    formations.to_csv(run_dir / "formation_log.csv", index=False)
    ords.to_csv(run_dir / "orders.csv", index=False)
    spreads.to_csv(run_dir / "spread_diagnostics.csv", index=False)
    fees.to_csv(run_dir / "fees.csv", index=False)
    funding.to_csv(run_dir / "funding.csv", index=False)
    pd.DataFrame().to_csv(run_dir / "exceptions.csv", index=False)
    # MEGA_PLAN section 13: CPCV uses the post-warm-up hourly return series from
    # trading_start onward (not the pre-trading warm-up that precedes 2021-01-04).
    metric_eq = eq[pd.to_datetime(eq["timestamp"], utc=True) >= start].reset_index(drop=True)
    cpcv = run_cpcv_diagnostic(metric_eq, trades=tr, fees=fees)
    cpcv.to_csv(run_dir / "cpcv_metrics.csv", index=False)
    year_attr = year_attribution(tr)
    year_attr.to_csv(run_dir / "year_attribution.csv", index=False)
    synthetic_ou = synthetic_ou_from_spreads(spreads, **synthetic_ou_kwargs_from_config(config))
    synthetic_ou.to_csv(run_dir / "synthetic_ou_metrics.csv", index=False)
    metrics = pair_metrics(metric_eq, tr, pair_id, spec)
    metrics["formation_mode"] = formation_mode
    metrics["side_filter"] = side_filter
    metrics["allowed_entry_hours"] = None if allowed_entry_hours is None else sorted(allowed_entry_hours)
    metrics["entry_z_abs"] = float(config.data["trading"]["entry_z_abs"])
    metrics["exit_z_abs"] = float(config.data["trading"]["exit_z_abs"])
    metrics["stop_z_abs"] = float(config.data["trading"]["stop_z_abs"])
    metrics["fee_bps_per_leg_per_execution"] = float(config.data["costs"]["fee_and_slippage_bps_per_leg_per_execution"])
    metrics["pair_loss_stop_equity_fraction"] = float(config.data["trading"]["pair_loss_stop_equity_fraction"])
    metrics["source_config_sha256"] = config.sha256
    metrics["run_config_sha256"] = (run_dir / "config_sha256.txt").read_text(encoding="utf-8")
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")
    (run_dir / "report.md").write_text(pair_report(metrics), encoding="utf-8")
    return run_dir


def _write_run_snapshots(run_dir: Path, config: LockedConfig, pair_id: str, clean_dir: Path) -> None:
    config_text = yaml.safe_dump(config.data, sort_keys=False)
    run_sha = hashlib.sha256(config_text.encode("utf-8")).hexdigest()
    (run_dir / "config_used.yaml").write_text(config_text, encoding="utf-8")
    (run_dir / "config_sha256.txt").write_text(run_sha, encoding="utf-8")
    (run_dir / "source_config_sha256.txt").write_text(config.sha256, encoding="utf-8")
    raw_manifest = raw_data_dir() / "raw_manifest.parquet"
    if raw_manifest.exists():
        shutil.copy2(raw_manifest, run_dir / "raw_manifest_snapshot.parquet")
    else:
        pd.DataFrame().to_parquet(run_dir / "raw_manifest_snapshot.parquet", index=False)
    spec = EXPECTED_PAIRS[pair_id]
    rows = []
    for symbol in [spec["A"], spec["B"]]:
        path = clean_dir / f"{symbol}_1h.parquet"
        if path.exists():
            df = pd.read_parquet(path, columns=["timestamp"])
            rows.append(
                {
                    "symbol": symbol,
                    "path": str(path),
                    "sha256": file_sha256(path),
                    "row_count": len(df),
                    "start": str(pd.to_datetime(df["timestamp"], utc=True).min()),
                    "end": str(pd.to_datetime(df["timestamp"], utc=True).max()),
                }
            )
    pd.DataFrame(rows).to_parquet(run_dir / "clean_data_manifest.parquet", index=False)


def fees_from_trades(trades: pd.DataFrame) -> pd.DataFrame:
    if trades.empty:
        return pd.DataFrame(columns=["timestamp", "trade_id", "pair_id", "kind", "fee"])
    rows = []
    for row in trades.itertuples(index=False):
        rows.append({"timestamp": row.entry_time, "trade_id": row.trade_id, "pair_id": row.pair_id, "kind": "entry", "fee": row.entry_fee})
        rows.append({"timestamp": row.exit_time, "trade_id": row.trade_id, "pair_id": row.pair_id, "kind": "exit", "fee": row.exit_fee})
    return pd.DataFrame(rows)


def funding_from_trades(trades: pd.DataFrame) -> pd.DataFrame:
    if trades.empty:
        return pd.DataFrame(columns=["trade_id", "pair_id", "funding_pnl"])
    return trades[["trade_id", "pair_id", "funding_pnl"]].copy()


def pair_metrics(equity: pd.DataFrame, trades: pd.DataFrame, pair_id: str, spec: dict) -> dict:
    ret = equity["hourly_return"].fillna(0.0).astype(float)
    eq = equity["equity"].astype(float)
    total_return = float(eq.iloc[-1] / eq.iloc[0] - 1.0)
    years = len(ret) / (365.25 * 24.0)
    annualized_return = float((1 + total_return) ** (1 / years) - 1) if years > 0 else 0.0
    annualized_vol = float(ret.std(ddof=1) * math.sqrt(365.25 * 24.0))
    sharpe = annualized_return / annualized_vol if annualized_vol > 0 else 0.0
    dd = float((eq / eq.cummax() - 1.0).min())
    net_pnl = float(eq.iloc[-1] - eq.iloc[0])
    fees = float(trades["entry_fee"].sum() + trades["exit_fee"].sum()) if not trades.empty else 0.0
    return {
        "pair_id": pair_id,
        "asset_a": spec["A"],
        "asset_b": spec["B"],
        "start": str(equity["timestamp"].iloc[0]),
        "end": str(equity["timestamp"].iloc[-1]),
        "hours": int(len(equity)),
        "years": years,
        "trade_count": int(len(trades)),
        "total_return": total_return,
        "annualized_return": annualized_return,
        "annualized_volatility": annualized_vol,
        "annualized_sharpe": sharpe,
        "max_drawdown": dd,
        "net_pnl": net_pnl,
        "fees": fees,
        "funding_pnl": float(trades["funding_pnl"].sum()) if not trades.empty else 0.0,
        "return_on_cost": net_pnl / fees if fees > 0 else None,
        "hit_rate": float((trades["net_pnl"] > 0).mean()) if not trades.empty else 0.0,
        "average_holding_period_hours": float(trades["holding_period_hours"].mean()) if not trades.empty else 0.0,
    }


def year_attribution(trades: pd.DataFrame) -> pd.DataFrame:
    if trades.empty:
        return pd.DataFrame(columns=["year", "trade_count", "net_pnl", "hit_rate", "average_holding_period_hours"])
    t = trades.copy()
    t["entry_time"] = pd.to_datetime(t["entry_time"], utc=True)
    t["year"] = t["entry_time"].dt.year
    return (
        t.groupby("year")
        .agg(
            trade_count=("net_pnl", "size"),
            net_pnl=("net_pnl", "sum"),
            hit_rate=("net_pnl", lambda s: float((s > 0).mean())),
            average_holding_period_hours=("holding_period_hours", "mean"),
        )
        .reset_index()
    )


def pair_report(metrics: dict) -> str:
    lines = [
        "# Focused Pair Backtest",
        "",
        "This is a focused research run. It does not replace the locked CETUS-8 deployment report.",
        "",
    ]
    for key, value in metrics.items():
        lines.append(f"- {key}: {value}")
    return "\n".join(lines) + "\n"
