from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from pandas.errors import EmptyDataError

from cetus8.config import load_config

MANDATORY_OUTPUT_FILES = [
    "config_used.yaml",
    "config_sha256.txt",
    "raw_manifest_snapshot.parquet",
    "clean_data_manifest.parquet",
    "equity_curve.csv",
    "hourly_positions.csv",
    "trades.csv",
    "orders.csv",
    "funding.csv",
    "fees.csv",
    "formation_log.csv",
    "pair_week_log.csv",
    "exposure_by_symbol.csv",
    "exceptions.csv",
    "metrics.json",
    "cpcv_metrics.csv",
    "synthetic_ou_metrics.csv",
    "pair_attribution.csv",
    "regime_attribution.csv",
]


def _read_csv_or_empty(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path)
    except (FileNotFoundError, EmptyDataError):
        return pd.DataFrame()


def _deployment_status(run_dir: Path, metrics: dict) -> str:
    if not (run_dir / "config_used.yaml").exists():
        return "NOT_DEPLOYABLE"
    cfg = load_config(run_dir / "config_used.yaml")
    h = cfg.data["deployment_hurdles"]
    cpcv_path = run_dir / "cpcv_metrics.csv"
    exceptions_path = run_dir / "exceptions.csv"
    cpcv = _read_csv_or_empty(cpcv_path)
    exceptions = _read_csv_or_empty(exceptions_path)
    missing_files = [name for name in MANDATORY_OUTPUT_FILES if not (run_dir / name).exists()]
    median_cpcv = float(cpcv["sharpe"].median()) if not cpcv.empty and "sharpe" in cpcv else None
    p25_cpcv = float(cpcv["sharpe"].quantile(0.25)) if not cpcv.empty and "sharpe" in cpcv else None
    metrics["median_CPCV_sharpe"] = median_cpcv
    metrics["p25_CPCV_sharpe"] = p25_cpcv
    metrics["missing_mandatory_files"] = missing_files
    checks = [
        metrics.get("annualized_sharpe", -999) > h["annualized_sharpe_min"],
        metrics.get("psr_0", 0) > h["psr_0_min"],
        metrics.get("dsr_trial_count_1", 0) > h["dsr_min"],
        abs(metrics.get("max_drawdown", -999)) < h["max_drawdown_abs_max"],
        metrics.get("return_on_cost") is not None and metrics.get("return_on_cost") > h["return_on_cost_min"],
        metrics.get("btc_correlation") is not None and abs(metrics.get("btc_correlation")) < h["abs_corr_btc_max"],
        metrics.get("eth_correlation") is not None and abs(metrics.get("eth_correlation")) < h["abs_corr_eth_max"],
        median_cpcv is not None and median_cpcv > h["median_cpcv_sharpe_min"],
        p25_cpcv is not None and p25_cpcv > h["p25_cpcv_sharpe_min"],
        not missing_files,
        exceptions.empty,
    ]
    return "DEPLOYABLE" if all(checks) else "NOT_DEPLOYABLE"


def build_report(run_dir: Path) -> Path:
    metrics_path = run_dir / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
    status = _deployment_status(run_dir, metrics) if metrics else "NOT_DEPLOYABLE"
    metrics["deployment_status"] = status
    metrics_path.write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")
    lines = [
        "# CETUS-8_LOCKED Backtest Report",
        "",
        f"Status: {status}",
        "",
        "## Metrics",
        "",
    ]
    for key in sorted(metrics):
        lines.append(f"- {key}: {metrics[key]}")
    out = run_dir / "report.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out
