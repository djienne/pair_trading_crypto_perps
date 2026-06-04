from __future__ import annotations

import pandas as pd
import pytest

from cetus8.config import load_config
from cetus8.data.normalize import CLEAN_COLUMNS
from cetus8.data.validate import clean_file_manifest


def test_clean_schema_contains_required_flags():
    for col in [
        "valid_for_signal",
        "valid_for_execution",
        "valid_for_formation_price",
        "valid_for_formation_spread",
    ]:
        assert col in CLEAN_COLUMNS


def test_clean_manifest_rejects_wrong_calendar(tmp_path):
    cfg = load_config("configs/cetus8_locked.yaml")
    cfg.data["symbols"] = ["BTCUSDT"]
    df = pd.DataFrame({"timestamp": pd.date_range("2020-01-01", periods=2, freq="h", tz="UTC")})
    for col in CLEAN_COLUMNS:
        if col not in df:
            df[col] = None
    df["symbol"] = "BTCUSDT"
    df.to_parquet(tmp_path / "BTCUSDT_1h.parquet", index=False)
    with pytest.raises(ValueError, match="row count"):
        clean_file_manifest(cfg, tmp_path)
