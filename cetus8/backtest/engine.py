from __future__ import annotations

import json
import math
import shutil
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from cetus8.backtest.accounting import trade_mark_pnl
from cetus8.backtest.execution import build_trade, execution_fee
from cetus8.backtest.funding import funding_cashflow
from cetus8.backtest.portfolio import Portfolio
from cetus8.backtest.trade_lifecycle import time_stop_hours
from cetus8.config import LockedConfig
from cetus8.constants import raw_data_dir, resolve_clean_dir, resolve_runs_dir
from cetus8.data.calendars import hourly_index
from cetus8.data.validate import clean_file_manifest
from cetus8.schemas import FormationResult, Trade
from cetus8.strategy.formation import load_clean_data, run_formation
from cetus8.strategy.kalman import KalmanSpread
from cetus8.strategy.risk import caps_allow_entry, exposures_by_symbol
from cetus8.strategy.signals import entry_side, exit_reason_for_z
from cetus8.strategy.sizing import gross_notional, unit_daily_sigma
from cetus8.reporting.metrics import compute_metrics


class BacktestEngine:
    def __init__(self, config: LockedConfig, clean_dir: Path | None = None):
        self.config = config
        self.clean_dir = resolve_clean_dir(clean_dir)
        self.clean = load_clean_data(config, self.clean_dir)
        self.portfolio = Portfolio()
        self.current_selected: dict[str, FormationResult] = {}
        self.kalman: dict[str, KalmanSpread] = {}
        self.cooldowns: dict[str, pd.Timestamp] = {}
        self.pending: list[dict] = []
        self.next_trade_id = 1
        self.rows_equity: list[dict] = []
        self.rows_orders: list[dict] = []
        self.rows_trades: list[dict] = []
        self.rows_funding: list[dict] = []
        self.rows_fees: list[dict] = []
        self.rows_formations: list[dict] = []
        self.rows_positions: list[dict] = []
        self.rows_exposure: list[dict] = []
        self.rows_exceptions: list[dict] = []
        self.rows_spreads: list[dict] = []
        self.latest_z: dict[str, dict] = {}

    def run(self, run_dir: Path | None = None) -> Path:
        if run_dir is None:
            run_dir = make_run_dir(self.config)
        self._copy_run_inputs(run_dir)
        start = self.config.ts("calendar", "data_start")
        end = self.config.ts("calendar", "terminal_liquidation_time")
        for ts in hourly_index(start, end):
            self._apply_funding(ts)
            self._execute_pending(ts)
            self._mark_to_market(ts)
            if self._is_formation_time(ts):
                self._run_formation(ts)
            self._close_deselected(ts)
            self._check_exits(ts)
            self._update_kalman_and_entries(ts)
            if ts == end:
                self._terminal_liquidate(ts)
            self._write_hourly_state(ts)
        self._write_outputs(run_dir)
        return run_dir

    def _copy_run_inputs(self, run_dir: Path) -> None:
        run_dir.mkdir(parents=True, exist_ok=False)
        shutil.copy2(self.config.path, run_dir / "config_used.yaml")
        (run_dir / "config_sha256.txt").write_text(self.config.sha256, encoding="utf-8")
        raw_manifest = raw_data_dir() / "raw_manifest.parquet"
        if raw_manifest.exists():
            shutil.copy2(raw_manifest, run_dir / "raw_manifest_snapshot.parquet")
        else:
            pd.DataFrame().to_parquet(run_dir / "raw_manifest_snapshot.parquet")
        try:
            manifest = clean_file_manifest(self.config, self.clean_dir)
        except FileNotFoundError:
            manifest = pd.DataFrame()
        manifest.to_parquet(run_dir / "clean_data_manifest.parquet", index=False)

    def _is_formation_time(self, ts: pd.Timestamp) -> bool:
        return ts.weekday() == 0 and ts.hour == 0

    def _run_formation(self, ts: pd.Timestamp) -> None:
        if ts < self.config.ts("calendar", "trading_start"):
            return
        results = run_formation(self.config, self.clean, ts)
        new_selected = {r.pair_id: r for r in results if r.selected}
        next_kalman: dict[str, KalmanSpread] = {}
        for pair_id, r in new_selected.items():
            if pair_id in self.kalman:
                next_kalman[pair_id] = self.kalman[pair_id]
                next_kalman[pair_id].residual_variance = float(r.residual_variance)
                continue
            next_kalman[pair_id] = KalmanSpread(
                beta=float(r.beta_180),
                alpha=float(r.alpha_180),
                residual_variance=float(r.residual_variance),
                delta=float(self.config.data["kalman"]["delta"]),
                p0_diagonal=float(self.config.data["kalman"]["p0_diagonal"]),
                z_window=int(self.config.data["kalman"]["z_window_hours"]),
                z_cap_abs=float(self.config.data["kalman"]["z_cap_abs"]),
            )
        self.current_selected = new_selected
        self.kalman = next_kalman
        for result in results:
            row = asdict(result)
            row["config_sha256"] = self.config.sha256
            self.rows_formations.append(row)

    def _apply_funding(self, ts: pd.Timestamp) -> None:
        for trade in list(self.portfolio.open_trades):
            cashflow = 0.0
            for leg in trade.legs:
                row = self.clean[leg.symbol].loc[ts]
                if bool(row["is_funding_timestamp"]):
                    cf = funding_cashflow(leg.side, float(row["funding_rate"]), leg.quantity, float(row["mark_close"]))
                    cashflow += cf
                    self.rows_funding.append(
                        {
                            "timestamp": ts,
                            "trade_id": trade.trade_id,
                            "pair_id": trade.pair_id,
                            "symbol": leg.symbol,
                            "side": leg.side,
                            "funding_rate": float(row["funding_rate"]),
                            "cashflow": cf,
                            "config_sha256": self.config.sha256,
                        }
                    )
            if cashflow:
                trade.funding_pnl += cashflow
                trade.net_pnl += cashflow
                self.portfolio.cash += cashflow
                self.portfolio.equity += cashflow

    def _execute_pending(self, ts: pd.Timestamp) -> None:
        due = [order for order in self.pending if order["execute_time"] == ts]
        self.pending = [order for order in self.pending if order["execute_time"] != ts]
        for order in due:
            if order["type"] == "open":
                self._execute_open(order, ts)
            elif order["type"] == "close":
                self._execute_close(order, ts)

    def _execute_open(self, order: dict, ts: pd.Timestamp) -> None:
        r = order["formation"]
        row_a = self.clean[r.asset_a].loc[ts]
        row_b = self.clean[r.asset_b].loc[ts]
        if not bool(row_a["valid_for_execution"]) or not bool(row_b["valid_for_execution"]):
            self.rows_exceptions.append({"timestamp": ts, "pair_id": r.pair_id, "type": "open_invalid_execution"})
            return
        fee_bps = float(self.config.data["costs"]["fee_and_slippage_bps_per_leg_per_execution"])
        trade = build_trade(
            trade_id=self.next_trade_id,
            pair_id=r.pair_id,
            asset_a=r.asset_a,
            asset_b=r.asset_b,
            side=order["side"],
            entry_signal_time=order["signal_time"],
            entry_time=ts,
            entry_equity=self.portfolio.equity,
            beta_entry=order["beta_entry"],
            gross_notional=order["gross_notional"],
            half_life_hours=float(r.half_life_hours),
            time_stop_hours=time_stop_hours(
                float(r.half_life_hours),
                int(self.config.data["trading"]["min_time_stop_hours"]),
                int(self.config.data["trading"]["max_time_stop_hours"]),
                float(self.config.data["trading"]["time_stop_half_life_multiplier"]),
            ),
            open_a=float(row_a["trade_open"]),
            open_b=float(row_b["trade_open"]),
            fee_bps=fee_bps,
        )
        self.next_trade_id += 1
        self.portfolio.open_trade(trade)
        self.rows_fees.append({"timestamp": ts, "trade_id": trade.trade_id, "pair_id": trade.pair_id, "fee": trade.entry_fee, "kind": "entry"})
        self.rows_orders.append({**order, "status": "filled", "trade_id": trade.trade_id, "config_sha256": self.config.sha256})

    def _execute_close(self, order: dict, ts: pd.Timestamp) -> None:
        trade = order["trade"]
        row_a = self.clean[trade.asset_a].loc[ts]
        row_b = self.clean[trade.asset_b].loc[ts]
        if not bool(row_a["valid_for_execution"]) or not bool(row_b["valid_for_execution"]):
            self.rows_exceptions.append({"timestamp": ts, "pair_id": trade.pair_id, "type": "close_invalid_execution"})
            return
        exit_prices = {trade.asset_a: float(row_a["trade_open"]), trade.asset_b: float(row_b["trade_open"])}
        gross_pnl = trade_mark_pnl(trade, exit_prices)
        fee_bps = float(self.config.data["costs"]["fee_and_slippage_bps_per_leg_per_execution"])
        exit_fee = sum(execution_fee(abs(leg.quantity) * exit_prices[leg.symbol], fee_bps) for leg in trade.legs)
        trade.exit_time = ts
        trade.exit_reason = order["reason"]
        trade.gross_trading_pnl = gross_pnl
        trade.exit_fee = exit_fee
        trade.net_pnl = gross_pnl + trade.funding_pnl - trade.entry_fee - trade.exit_fee
        self.portfolio.close_trade(trade)
        self.cooldowns[trade.pair_id] = ts + pd.Timedelta(hours=int(self.config.data["trading"]["cooldown_hours"]))
        self.rows_fees.append({"timestamp": ts, "trade_id": trade.trade_id, "pair_id": trade.pair_id, "fee": trade.exit_fee, "kind": "exit"})
        self.rows_trades.append(trade_to_row(trade, self.config.sha256))
        self.rows_orders.append({"timestamp": ts, "type": "close", "status": "filled", "trade_id": trade.trade_id, "reason": order["reason"], "config_sha256": self.config.sha256})

    def _mark_to_market(self, ts: pd.Timestamp) -> None:
        marks = {}
        for symbol, df in self.clean.items():
            if ts in df.index:
                marks[symbol] = float(df.loc[ts, "mark_close"])
        open_pnl = sum(trade_mark_pnl(t, marks) for t in self.portfolio.open_trades)
        self.portfolio.equity = self.portfolio.cash + open_pnl

    def _close_deselected(self, ts: pd.Timestamp) -> None:
        if not self._is_formation_time(ts):
            return
        for trade in list(self.portfolio.open_trades):
            if trade.pair_id not in self.current_selected:
                self._schedule_close(trade, ts, "weekly_invalidation")

    def _check_exits(self, ts: pd.Timestamp) -> None:
        for trade in list(self.portfolio.open_trades):
            if any(o.get("trade") is trade for o in self.pending if o["type"] == "close"):
                continue
            z = self.latest_z.get(trade.pair_id, {}).get("z_signal")
            reason = exit_reason_for_z(
                trade.side,
                z,
                float(self.config.data["trading"]["exit_z_abs"]),
                float(self.config.data["trading"]["stop_z_abs"]),
            )
            marks = {
                trade.asset_a: float(self.clean[trade.asset_a].loc[ts, "mark_close"]),
                trade.asset_b: float(self.clean[trade.asset_b].loc[ts, "mark_close"]),
            }
            current_net = trade_mark_pnl(trade, marks) + trade.funding_pnl - trade.entry_fee
            if current_net <= -float(self.config.data["trading"]["pair_loss_stop_equity_fraction"]) * trade.entry_equity:
                reason = reason or "pair_loss_stop"
            age = int((ts - trade.entry_time).total_seconds() // 3600)
            if age >= trade.time_stop_hours:
                reason = reason or "time_stop"
            if reason:
                self._schedule_close(trade, ts, reason)

    def _update_kalman_and_entries(self, ts: pd.Timestamp) -> None:
        if ts < self.config.ts("calendar", "trading_start") or ts > self.config.ts("calendar", "trading_end"):
            return
        entry_candidates = []
        for pair_id, formation in self.current_selected.items():
            row_a = self.clean[formation.asset_a].loc[ts]
            row_b = self.clean[formation.asset_b].loc[ts]
            if not bool(row_a["valid_for_signal"]) or not bool(row_b["valid_for_signal"]):
                continue
            y = math.log(float(row_a["mark_close"]))
            x = math.log(float(row_b["mark_close"]))
            zrow = self.kalman[pair_id].update(y, x)
            self.latest_z[pair_id] = zrow
            self.rows_spreads.append(
                {
                    "timestamp": ts,
                    "pair_id": pair_id,
                    "spread": zrow["spread"],
                    "z_uncapped": zrow["z_uncapped"],
                    "z_signal": zrow["z_signal"],
                    "beta": zrow["beta"],
                    "alpha": zrow["alpha"],
                    "open_trade": any(t.pair_id == pair_id for t in self.portfolio.open_trades),
                    "config_sha256": self.config.sha256,
                }
            )
            has_open = any(t.pair_id == pair_id for t in self.portfolio.open_trades)
            if has_open or any(o.get("pair_id") == pair_id and o["type"] == "open" for o in self.pending):
                continue
            if ts > self.config.ts("calendar", "no_new_entries_after"):
                continue
            cooldown_until = self.cooldowns.get(pair_id)
            if cooldown_until is not None and ts < cooldown_until:
                continue
            side = entry_side(zrow["z_signal"], float(self.config.data["trading"]["entry_z_abs"]))
            if side:
                strength = abs(float(zrow["z_signal"])) - float(self.config.data["trading"]["entry_z_abs"])
                entry_candidates.append((strength, formation, side, zrow))
        for _, formation, side, zrow in sorted(entry_candidates, key=lambda item: item[0], reverse=True):
            self._schedule_open_if_allowed(formation, side, zrow, ts)

    def _schedule_open_if_allowed(self, formation: FormationResult, side: str, zrow: dict, signal_time: pd.Timestamp) -> None:
        execute_time = signal_time + pd.Timedelta(hours=1)
        row_a = self.clean[formation.asset_a].loc[:signal_time]
        row_b = self.clean[formation.asset_b].loc[:signal_time]
        sigma = unit_daily_sigma(
            row_a["mark_close"],
            row_b["mark_close"],
            abs(float(zrow["beta"])),
            int(self.config.data["sizing"]["lookback_days"]),
        )
        gross = gross_notional(self.portfolio.equity, sigma, self.config.data["sizing"])
        if gross is None:
            return
        n_a = gross / (1 + abs(float(zrow["beta"])))
        n_b = abs(float(zrow["beta"])) * gross / (1 + abs(float(zrow["beta"])))
        if side == "long_spread":
            new_exp = {formation.asset_a: n_a, formation.asset_b: -n_b}
        else:
            new_exp = {formation.asset_a: -n_a, formation.asset_b: n_b}
        if not caps_allow_entry(
            self.portfolio.open_trades,
            new_exp,
            self.portfolio.equity,
            self.config.data["sizing"],
            int(self.config.data["trading"]["max_active_pairs"]),
        ):
            return
        self.pending.append(
            {
                "timestamp": signal_time,
                "execute_time": execute_time,
                "type": "open",
                "pair_id": formation.pair_id,
                "formation": formation,
                "side": side,
                "beta_entry": float(zrow["beta"]),
                "gross_notional": gross,
                "z_signal": zrow["z_signal"],
            }
        )

    def _schedule_close(self, trade: Trade, signal_time: pd.Timestamp, reason: str) -> None:
        self.pending.append({"timestamp": signal_time, "execute_time": signal_time + pd.Timedelta(hours=1), "type": "close", "trade": trade, "reason": reason})

    def _terminal_liquidate(self, ts: pd.Timestamp) -> None:
        for trade in list(self.portfolio.open_trades):
            self._execute_close({"trade": trade, "reason": "terminal_liquidation"}, ts)

    def _write_hourly_state(self, ts: pd.Timestamp) -> None:
        exposure = exposures_by_symbol(self.portfolio.open_trades)
        prev_equity = self.rows_equity[-1]["equity"] if self.rows_equity else self.portfolio.equity
        hourly_return = 0.0 if prev_equity == 0 else self.portfolio.equity / prev_equity - 1.0
        self.rows_equity.append({"timestamp": ts, "cash": self.portfolio.cash, "equity": self.portfolio.equity, "hourly_return": hourly_return, "config_sha256": self.config.sha256})
        self.rows_exposure.append({"timestamp": ts, **exposure, "config_sha256": self.config.sha256})
        for trade in self.portfolio.open_trades:
            self.rows_positions.append({"timestamp": ts, "trade_id": trade.trade_id, "pair_id": trade.pair_id, "gross_notional": trade.gross_notional, "config_sha256": self.config.sha256})

    def _write_outputs(self, run_dir: Path) -> None:
        write_csv(run_dir / "equity_curve.csv", self.rows_equity)
        write_csv(run_dir / "hourly_positions.csv", self.rows_positions)
        write_csv(run_dir / "trades.csv", self.rows_trades)
        write_csv(run_dir / "orders.csv", sanitize_rows(self.rows_orders))
        write_csv(run_dir / "funding.csv", self.rows_funding)
        write_csv(run_dir / "fees.csv", self.rows_fees)
        write_csv(run_dir / "formation_log.csv", sanitize_rows(self.rows_formations))
        write_csv(run_dir / "pair_week_log.csv", sanitize_rows(self.rows_formations))
        write_csv(run_dir / "exposure_by_symbol.csv", self.rows_exposure)
        write_csv(run_dir / "exceptions.csv", self.rows_exceptions)
        write_csv(run_dir / "spread_diagnostics.csv", self.rows_spreads)
        metrics = compute_metrics(
            pd.DataFrame(self.rows_equity),
            pd.DataFrame(self.rows_trades),
            pd.DataFrame(self.rows_fees),
            self.clean,
            self.config.sha256,
        )
        (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")


def make_run_dir(config: LockedConfig) -> Path:
    runs = resolve_runs_dir()
    base = runs / "CETUS-8_LOCKED_20200104_20251231"
    if not base.exists():
        return base
    stamp = pd.Timestamp.utcnow().strftime("%Y%m%dT%H%M%SZ")
    return runs / f"CETUS-8_LOCKED_20200104_20251231_{stamp}"


def sanitize_rows(rows: list[dict]) -> list[dict]:
    out = []
    for row in rows:
        clean = {}
        for key, value in row.items():
            if key in {"formation", "trade"}:
                continue
            clean[key] = value
        out.append(clean)
    return out


def write_csv(path: Path, rows: list[dict]) -> None:
    pd.DataFrame(rows).to_csv(path, index=False)


def trade_to_row(trade: Trade, config_sha256: str) -> dict:
    return {
        "trade_id": trade.trade_id,
        "pair_id": trade.pair_id,
        "asset_a": trade.asset_a,
        "asset_b": trade.asset_b,
        "side": trade.side,
        "entry_signal_time": trade.entry_signal_time,
        "entry_time": trade.entry_time,
        "exit_time": trade.exit_time,
        "exit_reason": trade.exit_reason,
        "entry_equity": trade.entry_equity,
        "beta_entry": trade.beta_entry,
        "gross_notional": trade.gross_notional,
        "half_life_hours": trade.half_life_hours,
        "time_stop_hours": trade.time_stop_hours,
        "entry_fee": trade.entry_fee,
        "exit_fee": trade.exit_fee,
        "funding_pnl": trade.funding_pnl,
        "gross_trading_pnl": trade.gross_trading_pnl,
        "net_pnl": trade.net_pnl,
        "holding_period_hours": int((trade.exit_time - trade.entry_time).total_seconds() // 3600) if trade.exit_time is not None else None,
        "config_sha256": config_sha256,
    }
