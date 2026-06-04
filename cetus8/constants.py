from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "configs" / "cetus8_locked.yaml"


def _env_path(name: str, default: Path) -> Path:
    value = os.environ.get(name)
    if not value:
        return default
    return Path(value).expanduser().resolve()


def data_root_dir() -> Path:
    return _env_path("CETUS8_DATA_ROOT", PROJECT_ROOT / "data")


def raw_data_dir() -> Path:
    return data_root_dir() / "raw"


def clean_data_dir() -> Path:
    return data_root_dir() / "clean"


def runs_dir() -> Path:
    return _env_path("CETUS8_RUNS_DIR", PROJECT_ROOT / "runs")


def reports_dir() -> Path:
    return _env_path("CETUS8_REPORTS_DIR", PROJECT_ROOT / "reports")


def resolve_raw_dir(path: Path | None = None) -> Path:
    return raw_data_dir() if path is None else Path(path)


def resolve_clean_dir(path: Path | None = None) -> Path:
    return clean_data_dir() if path is None else Path(path)


def resolve_runs_dir(path: Path | None = None) -> Path:
    return runs_dir() if path is None else Path(path)


def resolve_reports_dir(path: Path | None = None) -> Path:
    return reports_dir() if path is None else Path(path)


RAW_DATA_DIR = raw_data_dir()
CLEAN_DATA_DIR = clean_data_dir()
RUNS_DIR = runs_dir()
REPORTS_DIR = reports_dir()

EXPECTED_SYMBOLS = [
    "BTCUSDT",
    "ETHUSDT",
    "LTCUSDT",
    "BCHUSDT",
    "XRPUSDT",
    "XLMUSDT",
    "ETCUSDT",
    "BNBUSDT",
    "ADAUSDT",
    "DOTUSDT",
    "SOLUSDT",
    "AVAXUSDT",
    "OPUSDT",
    "ARBUSDT",
]

EXPECTED_PAIRS = {
    "P1": {"A": "ETHUSDT", "A_name": "ETH", "B": "BTCUSDT", "B_name": "BTC"},
    "P2": {"A": "LTCUSDT", "A_name": "LTC", "B": "BCHUSDT", "B_name": "BCH"},
    "P3": {"A": "XRPUSDT", "A_name": "XRP", "B": "XLMUSDT", "B_name": "XLM"},
    "P4": {"A": "ETCUSDT", "A_name": "ETC", "B": "ETHUSDT", "B_name": "ETH"},
    "P5": {"A": "BNBUSDT", "A_name": "BNB", "B": "ETHUSDT", "B_name": "ETH"},
    "P6": {"A": "ADAUSDT", "A_name": "ADA", "B": "DOTUSDT", "B_name": "DOT"},
    "P7": {"A": "SOLUSDT", "A_name": "SOL", "B": "AVAXUSDT", "B_name": "AVAX"},
    "P8": {"A": "OPUSDT", "A_name": "OP", "B": "ARBUSDT", "B_name": "ARB"},
}

HOURS_PER_YEAR = 365.25 * 24.0
STARTING_CAPITAL = 1_000_000.0
ROUND_TRIP_LOG_COST = 0.0040
