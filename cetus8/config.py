from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from cetus8.constants import EXPECTED_PAIRS, EXPECTED_SYMBOLS


ALLOWED_SCHEMA: dict[str, Any] = {
    "strategy_id": None,
    "locked": None,
    "calendar": {
        "timezone": None,
        "data_start": None,
        "trading_start": None,
        "trading_end": None,
        "terminal_liquidation_time": None,
        "no_new_entries_after": None,
        "bar_frequency": None,
        "formation_weekday": None,
        "formation_time": None,
    },
    "venue": {"exchange": None, "instrument_type": None, "account_currency": None},
    "symbols": None,
    "pairs": None,
    "formation": {
        "min_history_days": None,
        "window_days": None,
        "volume_lookback_days": None,
        "median_hourly_quote_volume_min": None,
        "p05_hourly_quote_volume_min": None,
        "median_spread_bps_max": None,
        "bookticker_hourly_coverage_min": None,
        "max_consecutive_price_gap_hours": None,
        "beta_min": None,
        "beta_max": None,
        "adf_lags": None,
        "adf_regression": None,
        "adf_autolag": None,
        "holm_alpha": None,
        "johansen_det_order": None,
        "johansen_k_ar_diff": None,
        "johansen_trace_column": None,
        "half_life_min_hours": None,
        "half_life_max_hours": None,
        "beta_stability_ratio_min": None,
        "beta_stability_ratio_max": None,
        "spread_vol_to_cost_min": None,
    },
    "kalman": {"delta": None, "p0_diagonal": None, "z_window_hours": None, "z_cap_abs": None},
    "trading": {
        "max_active_pairs": None,
        "one_pair_per_symbol": None,
        "entry_z_abs": None,
        "exit_z_abs": None,
        "stop_z_abs": None,
        "pair_loss_stop_equity_fraction": None,
        "min_time_stop_hours": None,
        "max_time_stop_hours": None,
        "time_stop_half_life_multiplier": None,
        "cooldown_hours": None,
        "execute_next_hour_open": None,
        "allow_rehedging": None,
        "allow_partial_entries": None,
    },
    "sizing": {
        "lookback_days": None,
        "var_confidence_z": None,
        "pair_var_budget_equity_fraction": None,
        "pair_gross_cap_equity_fraction": None,
        "portfolio_gross_cap_equity_fraction": None,
        "per_asset_abs_exposure_cap_equity_fraction": None,
    },
    "costs": {"fee_and_slippage_bps_per_leg_per_execution": None},
    "diagnostics": {
        "cpcv_blocks": None,
        "cpcv_test_blocks": None,
        "cpcv_purge_days": None,
        "cpcv_embargo_days": None,
        "synthetic_ou_paths_per_pair_week": None,
    },
    "deployment_hurdles": {
        "annualized_sharpe_min": None,
        "psr_0_min": None,
        "dsr_min": None,
        "max_drawdown_abs_max": None,
        "return_on_cost_min": None,
        "abs_corr_btc_max": None,
        "abs_corr_eth_max": None,
        "median_cpcv_sharpe_min": None,
        "p25_cpcv_sharpe_min": None,
    },
}


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class LockedConfig:
    path: Path
    data: dict[str, Any]
    sha256: str

    def ts(self, section: str, key: str) -> pd.Timestamp:
        return pd.Timestamp(self.data[section][key], tz="UTC")

    def section(self, name: str) -> dict[str, Any]:
        return self.data[name]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_keys(data: dict[str, Any], schema: dict[str, Any], prefix: str = "") -> None:
    actual = set(data)
    expected = set(schema)
    extra = sorted(actual - expected)
    missing = sorted(expected - actual)
    if extra:
        raise ConfigError(f"Unknown config key(s) at {prefix or '<root>'}: {extra}")
    if missing:
        raise ConfigError(f"Missing config key(s) at {prefix or '<root>'}: {missing}")
    for key, child_schema in schema.items():
        if isinstance(child_schema, dict):
            value = data[key]
            if not isinstance(value, dict):
                raise ConfigError(f"Config key {prefix + key} must be a mapping")
            _validate_keys(value, child_schema, f"{prefix}{key}.")


def validate_locked_config(data: dict[str, Any]) -> None:
    _validate_keys(data, ALLOWED_SCHEMA)
    if data["strategy_id"] != "CETUS-8_LOCKED":
        raise ConfigError("strategy_id must be CETUS-8_LOCKED")
    if data["locked"] is not True:
        raise ConfigError("locked must be true")
    if data["symbols"] != EXPECTED_SYMBOLS:
        raise ConfigError("symbols must exactly match the locked symbol list")
    if data["pairs"] != EXPECTED_PAIRS:
        raise ConfigError("pairs must exactly match the locked pair list")
    cal = data["calendar"]
    if cal["timezone"] != "UTC" or cal["bar_frequency"] != "1h":
        raise ConfigError("Only UTC 1h bars are allowed")
    if data["trading"]["allow_rehedging"] or data["trading"]["allow_partial_entries"]:
        raise ConfigError("Rehedging and partial entries must be disabled")


def load_config(path: str | Path) -> LockedConfig:
    cfg_path = Path(path)
    with cfg_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ConfigError("Config root must be a mapping")
    validate_locked_config(data)
    return LockedConfig(path=cfg_path, data=data, sha256=sha256_file(cfg_path))
