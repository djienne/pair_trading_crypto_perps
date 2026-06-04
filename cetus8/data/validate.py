from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from cetus8.config import LockedConfig
from cetus8.constants import resolve_clean_dir
from cetus8.data.normalize import CLEAN_COLUMNS


def clean_file_manifest(config: LockedConfig, clean_dir: Path | None = None) -> pd.DataFrame:
    clean_dir = resolve_clean_dir(clean_dir)
    records = []
    expected_index = pd.date_range(
        start=config.ts("calendar", "data_start"),
        end=config.ts("calendar", "terminal_liquidation_time"),
        freq="h",
        tz="UTC",
    )
    for symbol in config.data["symbols"]:
        path = clean_dir / f"{symbol}_1h.parquet"
        if not path.exists():
            raise FileNotFoundError(path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        df = pd.read_parquet(path)
        missing = [col for col in CLEAN_COLUMNS if col not in df.columns]
        if missing:
            raise ValueError(f"{path} missing columns: {missing}")
        timestamps = pd.to_datetime(df["timestamp"], utc=True)
        if len(df) != len(expected_index):
            raise ValueError(f"{path} row count {len(df)} != expected hourly rows {len(expected_index)}")
        if timestamps.duplicated().any():
            raise ValueError(f"{path} contains duplicate timestamps")
        if not timestamps.is_monotonic_increasing:
            raise ValueError(f"{path} timestamps are not sorted")
        if not timestamps.equals(expected_index.to_series(index=timestamps.index).reset_index(drop=True)):
            raise ValueError(f"{path} timestamps do not match required UTC hourly calendar")
        records.append(
            {
                "symbol": symbol,
                "path": str(path),
                "sha256": digest,
                "row_count": len(df),
                "start": str(df["timestamp"].min()),
                "end": str(df["timestamp"].max()),
            }
        )
    manifest = pd.DataFrame(records)
    manifest.to_parquet(clean_dir / "clean_data_manifest.parquet", index=False)
    return manifest
