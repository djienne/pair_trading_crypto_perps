from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import typer
from pandas.errors import EmptyDataError

from cetus8.backtest.engine import BacktestEngine
from cetus8.config import load_config
from cetus8.constants import CONFIG_PATH, raw_data_dir, resolve_runs_dir
from cetus8.data.download import download_archives, fetch_exchange_info, preflight_archive_size
from cetus8.data.normalize import normalize_all
from cetus8.data.raw_manifest import scan_raw_archives, write_manifest
from cetus8.data.validate import clean_file_manifest
from cetus8.diagnostics.cpcv import run_cpcv_diagnostic
from cetus8.diagnostics.attribution import pair_attribution, regime_attribution
from cetus8.diagnostics.synthetic_ou import synthetic_ou_from_spreads, synthetic_ou_kwargs_from_config
from cetus8.reporting.report_md import build_report as build_report_file
from cetus8.research.pair_backtest import download_essential_pair_archives, normalize_pair, run_pair_backtest as run_focused_pair_backtest

app = typer.Typer(no_args_is_help=True)


def _config(path: Path):
    return load_config(path)


def _latest_run() -> Path:
    runs_dir = resolve_runs_dir()
    runs = sorted(runs_dir.glob("CETUS-8_LOCKED_20200104_20251231*"), key=lambda p: p.stat().st_mtime)
    if not runs:
        raise typer.BadParameter("No run directory found")
    return runs[-1]


def _read_csv_or_empty(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path)
    except (FileNotFoundError, EmptyDataError):
        return pd.DataFrame()


def _write_download_preflight(preflight: dict) -> dict:
    raw_dir = Path(str(preflight["raw_dir"]))
    preflight_path = raw_dir / "download_preflight.json"
    enriched = {**preflight, "preflight_path": str(preflight_path)}
    preflight_path.write_text(json.dumps(enriched, indent=2, sort_keys=True), encoding="utf-8")
    return enriched


@app.command("validate-config")
def validate_config(config: Path = typer.Argument(CONFIG_PATH)) -> None:
    cfg = _config(config)
    typer.echo(json.dumps({"strategy_id": cfg.data["strategy_id"], "sha256": cfg.sha256}, indent=2))


@app.command("download-data")
def download_data(config: Path = typer.Option(CONFIG_PATH, "--config")) -> None:
    cfg = _config(config)
    fetch_exchange_info()
    preflight = preflight_archive_size(cfg)
    preflight = _write_download_preflight(preflight)
    typer.echo(json.dumps(preflight, indent=2))
    try:
        records = download_archives(cfg, preflight=preflight)
    except RuntimeError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(f"downloaded_or_reused={len(records)}")


@app.command("normalize-data")
def normalize_data(config: Path = typer.Option(CONFIG_PATH, "--config")) -> None:
    cfg = _config(config)
    normalize_all(cfg)
    typer.echo("normalized")


@app.command("validate-data")
def validate_data(config: Path = typer.Option(CONFIG_PATH, "--config")) -> None:
    cfg = _config(config)
    manifest = clean_file_manifest(cfg)
    typer.echo(manifest.to_string(index=False))


@app.command("rebuild-raw-manifest")
def rebuild_raw_manifest() -> None:
    raw_dir = raw_data_dir()
    records = scan_raw_archives(raw_dir)
    write_manifest(records, raw_dir)
    typer.echo(f"records={len(records)}")


@app.command("run-backtest")
def run_backtest(config: Path = typer.Option(CONFIG_PATH, "--config")) -> None:
    cfg = _config(config)
    engine = BacktestEngine(cfg)
    run_dir = engine.run()
    typer.echo(str(run_dir))


@app.command("run-diagnostics")
def run_diagnostics(config: Path = typer.Option(CONFIG_PATH, "--config"), run: str = typer.Option("latest", "--run")) -> None:
    cfg = _config(config)
    run_dir = _latest_run() if run == "latest" else Path(run)
    equity = _read_csv_or_empty(run_dir / "equity_curve.csv")
    trades = _read_csv_or_empty(run_dir / "trades.csv")
    fees = _read_csv_or_empty(run_dir / "fees.csv")
    # MEGA_PLAN section 13: CPCV runs on the post-warm-up series from trading_start.
    cpcv_equity = equity
    if not equity.empty and "timestamp" in equity:
        ts = pd.to_datetime(equity["timestamp"], utc=True)
        trading_start = cfg.ts("calendar", "trading_start")
        trading_end = cfg.ts("calendar", "trading_end")
        cpcv_equity = equity[(ts >= trading_start) & (ts <= trading_end)].reset_index(drop=True)
    cpcv = run_cpcv_diagnostic(
        cpcv_equity,
        trades=trades,
        fees=fees,
        n_blocks=int(cfg.data["diagnostics"]["cpcv_blocks"]),
        k=int(cfg.data["diagnostics"]["cpcv_test_blocks"]),
        purge_days=int(cfg.data["diagnostics"]["cpcv_purge_days"]),
        embargo_days=int(cfg.data["diagnostics"]["cpcv_embargo_days"]),
    )
    cpcv.to_csv(run_dir / "cpcv_metrics.csv", index=False)
    spreads = _read_csv_or_empty(run_dir / "spread_diagnostics.csv")
    synthetic_ou_from_spreads(spreads, **synthetic_ou_kwargs_from_config(cfg)).to_csv(
        run_dir / "synthetic_ou_metrics.csv", index=False
    )
    pair_attribution(trades).to_csv(run_dir / "pair_attribution.csv", index=False)
    regime_attribution(equity).to_csv(run_dir / "regime_attribution.csv", index=False)
    typer.echo(str(run_dir))


@app.command("build-report")
def build_report(config: Path = typer.Option(CONFIG_PATH, "--config"), run: str = typer.Option("latest", "--run")) -> None:
    _config(config)
    run_dir = _latest_run() if run == "latest" else Path(run)
    report = build_report_file(run_dir)
    typer.echo(str(report))


@app.command("run-pair-backtest")
def run_pair_backtest(
    pair_id: str = typer.Argument(...),
    config: Path = typer.Option(CONFIG_PATH, "--config"),
    download: bool = typer.Option(True, "--download/--no-download"),
    require_tests: bool = typer.Option(True, "--require-tests/--no-require-tests"),
    formation_mode: str | None = typer.Option(None, "--formation-mode"),
    side_filter: str = typer.Option("both", "--side-filter"),
    allowed_hours: str | None = typer.Option(None, "--allowed-hours"),
    entry_z: float | None = typer.Option(None, "--entry-z"),
    exit_z: float | None = typer.Option(None, "--exit-z"),
    stop_z: float | None = typer.Option(None, "--stop-z"),
    pair_loss_stop: float | None = typer.Option(None, "--pair-loss-stop"),
    z_window: int | None = typer.Option(None, "--z-window", help="Kalman z-score rolling window (hours)"),
    delta: float | None = typer.Option(None, "--delta", help="Kalman state-drift delta"),
    var_budget: float | None = typer.Option(
        None, "--var-budget", help="Per-pair VaR budget as equity fraction (leverage knob)"
    ),
    gross_cap: float | None = typer.Option(
        None, "--gross-cap", help="Per-pair gross notional cap as equity fraction"
    ),
) -> None:
    cfg = _config(config)
    if pair_id not in cfg.data["pairs"]:
        raise typer.BadParameter(f"Unknown locked pair id: {pair_id}")
    if entry_z is not None:
        cfg.data["trading"]["entry_z_abs"] = entry_z
    if exit_z is not None:
        cfg.data["trading"]["exit_z_abs"] = exit_z
    if stop_z is not None:
        cfg.data["trading"]["stop_z_abs"] = stop_z
    if pair_loss_stop is not None:
        cfg.data["trading"]["pair_loss_stop_equity_fraction"] = pair_loss_stop
    if z_window is not None:
        cfg.data["kalman"]["z_window_hours"] = z_window
    if delta is not None:
        cfg.data["kalman"]["delta"] = delta
    if var_budget is not None:
        cfg.data["sizing"]["pair_var_budget_equity_fraction"] = var_budget
    if gross_cap is not None:
        cfg.data["sizing"]["pair_gross_cap_equity_fraction"] = gross_cap
    if download:
        download_essential_pair_archives(cfg, pair_id)
    normalize_pair(cfg, pair_id)
    mode = formation_mode or ("strict" if require_tests else "light")
    hour_set = None
    if allowed_hours:
        hour_set = {int(part) for part in allowed_hours.split(",") if part.strip()}
    run_dir = run_focused_pair_backtest(
        cfg, pair_id, formation_mode=mode, side_filter=side_filter, allowed_entry_hours=hour_set
    )
    typer.echo(str(run_dir))


if __name__ == "__main__":
    app()
