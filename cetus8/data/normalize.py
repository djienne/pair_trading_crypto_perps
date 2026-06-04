from __future__ import annotations

import io
import sqlite3
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from cetus8.config import LockedConfig
from cetus8.constants import resolve_clean_dir, resolve_raw_dir

CLEAN_COLUMNS = [
    "timestamp",
    "symbol",
    "trade_open",
    "trade_high",
    "trade_low",
    "trade_close",
    "trade_volume_base",
    "trade_volume_quote",
    "trade_num_trades",
    "mark_open",
    "mark_high",
    "mark_low",
    "mark_close",
    "book_bid_median",
    "book_ask_median",
    "book_spread_bps_median",
    "bookticker_obs_count",
    "funding_rate",
    "is_funding_timestamp",
    "raw_trade_valid",
    "raw_mark_valid",
    "raw_bookticker_valid",
    "raw_funding_valid",
    "symbol_tradeable",
    "valid_for_signal",
    "valid_for_execution",
    "valid_for_formation_price",
    "valid_for_formation_spread",
    "isolated_interpolated_mark_gap",
]

BOOKTICKER_CHUNKSIZE = 1_000_000


def _read_zipped_csvs(paths: list[Path], names: list[str]) -> pd.DataFrame:
    frames = []
    for path in paths:
        with zipfile.ZipFile(path) as archive:
            csv_names = [n for n in archive.namelist() if n.endswith(".csv")]
            if not csv_names:
                continue
            with archive.open(csv_names[0]) as raw:
                frame = pd.read_csv(io.BytesIO(raw.read()), header=None)
        if frame.empty:
            continue
        first_value = pd.to_numeric(pd.Series([frame.iloc[0, 0]]), errors="coerce").iloc[0]
        if pd.isna(first_value):
            frame = frame.iloc[1:].reset_index(drop=True)
        frame = frame.iloc[:, : len(names)]
        frame.columns = names
        frames.append(frame)
    if not frames:
        return pd.DataFrame(columns=names)
    return pd.concat(frames, ignore_index=True)


def _iter_zipped_csv_chunks(path: Path, names: list[str], chunksize: int):
    with zipfile.ZipFile(path) as archive:
        csv_names = [n for n in archive.namelist() if n.endswith(".csv")]
        if not csv_names:
            return
        with archive.open(csv_names[0]) as raw:
            for chunk in pd.read_csv(raw, header=None, chunksize=chunksize):
                if chunk.empty:
                    continue
                first_value = pd.to_numeric(pd.Series([chunk.iloc[0, 0]]), errors="coerce").iloc[0]
                if pd.isna(first_value):
                    chunk = chunk.iloc[1:].reset_index(drop=True)
                if chunk.empty:
                    continue
                chunk = chunk.iloc[:, : len(names)]
                chunk.columns = names[: len(chunk.columns)]
                yield chunk


def _klines(raw_dir: Path, symbol: str, data_type: str) -> pd.DataFrame:
    paths = sorted((raw_dir / data_type / symbol).glob("*.zip"))
    names = [
        "open_time",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "close_time",
        "quote_volume",
        "num_trades",
        "taker_buy_base",
        "taker_buy_quote",
        "ignore",
    ]
    df = _read_zipped_csvs(paths, names)
    if df.empty:
        return df
    df["open_time"] = pd.to_numeric(df["open_time"], errors="coerce")
    df["timestamp"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    numeric = ["open", "high", "low", "close", "volume", "quote_volume", "num_trades"]
    df[numeric] = df[numeric].apply(pd.to_numeric, errors="coerce")
    return df


def _funding(raw_dir: Path, symbol: str) -> pd.DataFrame:
    paths = sorted((raw_dir / "funding_rate" / symbol).glob("*.zip"))
    names = ["calc_time", "funding_interval_hours", "last_funding_rate"]
    df = _read_zipped_csvs(paths, names)
    if df.empty:
        return pd.DataFrame(columns=["timestamp", "funding_rate"])
    time_col = "calc_time"
    if "fundingTime" in df.columns:
        time_col = "fundingTime"
    df[time_col] = pd.to_numeric(df[time_col], errors="coerce")
    df["timestamp"] = pd.to_datetime(df[time_col], unit="ms", utc=True).dt.floor("h")
    rate_col = "last_funding_rate" if "last_funding_rate" in df.columns else df.columns[-1]
    df["funding_rate"] = pd.to_numeric(df[rate_col], errors="coerce")
    return df[["timestamp", "funding_rate"]].dropna(subset=["timestamp"])


def _bookticker(raw_dir: Path, symbol: str) -> pd.DataFrame:
    paths = sorted((raw_dir / "bookticker" / symbol).glob("*.zip"))
    names = [
        "transaction_time",
        "event_time",
        "update_id",
        "symbol",
        "bid_price",
        "bid_qty",
        "ask_price",
        "ask_qty",
    ]
    if not paths:
        return pd.DataFrame(
            columns=[
                "timestamp",
                "book_bid_median",
                "book_ask_median",
                "book_spread_bps_median",
                "bookticker_obs_count",
            ]
        )
    rows = _bookticker_exact_rows(paths, names)
    if not rows:
        return pd.DataFrame(
            columns=[
                "timestamp",
                "book_bid_median",
                "book_ask_median",
                "book_spread_bps_median",
                "bookticker_obs_count",
            ]
        )
    return pd.DataFrame(rows).sort_values("timestamp").reset_index(drop=True)


def _bookticker_exact_rows(paths: list[Path], names: list[str]) -> list[dict]:
    with tempfile.TemporaryDirectory(prefix="cetus8_bookticker_") as tmp:
        conn = sqlite3.connect(Path(tmp) / "bookticker.sqlite")
        conn.execute("PRAGMA journal_mode = OFF")
        conn.execute("PRAGMA synchronous = OFF")
        conn.execute("PRAGMA temp_store = FILE")
        conn.execute(
            "CREATE TABLE bookticker (hour_ms INTEGER NOT NULL, bid REAL NOT NULL, ask REAL NOT NULL, spread REAL NOT NULL)"
        )
        total_rows = 0
        for path in paths:
            for df in _iter_zipped_csv_chunks(path, names, BOOKTICKER_CHUNKSIZE):
                time_col = "transaction_time"
                df[time_col] = pd.to_numeric(df[time_col], errors="coerce")
                df["bid_price"] = pd.to_numeric(df["bid_price"], errors="coerce")
                df["ask_price"] = pd.to_numeric(df["ask_price"], errors="coerce")
                hour_ms = (df[time_col] // 3_600_000) * 3_600_000
                mid = (df["bid_price"] + df["ask_price"]) / 2.0
                spread_bps = (df["ask_price"] - df["bid_price"]) / mid * 10000.0
                out = pd.DataFrame(
                    {
                        "hour_ms": hour_ms,
                        "bid": df["bid_price"],
                        "ask": df["ask_price"],
                        "spread": spread_bps,
                    }
                ).dropna()
                if out.empty:
                    continue
                records = list(out.itertuples(index=False, name=None))
                conn.executemany("INSERT INTO bookticker VALUES (?, ?, ?, ?)", records)
                total_rows += len(records)
        if total_rows == 0:
            conn.close()
            return []
        conn.execute("CREATE INDEX idx_bookticker_hour ON bookticker(hour_ms)")
        hour_rows = conn.execute(
            "SELECT hour_ms, COUNT(*) FROM bookticker GROUP BY hour_ms ORDER BY hour_ms"
        ).fetchall()
        rows = []
        for hour_ms, count in hour_rows:
            bid = _sqlite_exact_median(conn, hour_ms, "bid", count)
            ask = _sqlite_exact_median(conn, hour_ms, "ask", count)
            spread = _sqlite_exact_median(conn, hour_ms, "spread", count)
            rows.append(
                {
                    "timestamp": pd.to_datetime(int(hour_ms), unit="ms", utc=True),
                    "book_bid_median": bid,
                    "book_ask_median": ask,
                    "book_spread_bps_median": spread,
                    "bookticker_obs_count": int(count),
                }
            )
        conn.close()
        return rows


def _sqlite_exact_median(conn: sqlite3.Connection, hour_ms: int, column: str, count: int) -> float:
    offset = (count - 1) // 2
    limit = 2 if count % 2 == 0 else 1
    values = [
        row[0]
        for row in conn.execute(
            f"SELECT {column} FROM bookticker WHERE hour_ms = ? ORDER BY {column} LIMIT ? OFFSET ?",
            (int(hour_ms), limit, offset),
        ).fetchall()
    ]
    return float(np.mean(values))


def _mark_interpolation_flags(df: pd.DataFrame, max_gap: int) -> pd.Series:
    missing = df["mark_close"].isna()
    flags = pd.Series(False, index=df.index)
    group_id = (missing != missing.shift(fill_value=False)).cumsum()
    for _, idx in df[missing].groupby(group_id).groups.items():
        if len(idx) <= max_gap:
            flags.loc[idx] = True
    return flags


def normalize_symbol(
    config: LockedConfig,
    symbol: str,
    raw_dir: Path | None = None,
    clean_dir: Path | None = None,
) -> pd.DataFrame:
    raw_dir = resolve_raw_dir(raw_dir)
    clean_dir = resolve_clean_dir(clean_dir)
    start = config.ts("calendar", "data_start")
    end = config.ts("calendar", "terminal_liquidation_time")
    idx = pd.date_range(start=start, end=end, freq="h", tz="UTC")
    base = pd.DataFrame({"timestamp": idx, "symbol": symbol})

    trade = _klines(raw_dir, symbol, "trade_klines")
    if not trade.empty:
        trade = trade.rename(
            columns={
                "open": "trade_open",
                "high": "trade_high",
                "low": "trade_low",
                "close": "trade_close",
                "volume": "trade_volume_base",
                "quote_volume": "trade_volume_quote",
                "num_trades": "trade_num_trades",
            }
        )
        trade = trade[
            [
                "timestamp",
                "trade_open",
                "trade_high",
                "trade_low",
                "trade_close",
                "trade_volume_base",
                "trade_volume_quote",
                "trade_num_trades",
            ]
        ]
        base = base.merge(trade, on="timestamp", how="left")

    mark = _klines(raw_dir, symbol, "mark_klines")
    if not mark.empty:
        mark = mark.rename(
            columns={"open": "mark_open", "high": "mark_high", "low": "mark_low", "close": "mark_close"}
        )
        mark = mark[["timestamp", "mark_open", "mark_high", "mark_low", "mark_close"]]
        base = base.merge(mark, on="timestamp", how="left")

    book = _bookticker(raw_dir, symbol)
    base = base.merge(book, on="timestamp", how="left")

    funding = _funding(raw_dir, symbol)
    base = base.merge(funding, on="timestamp", how="left")

    for col in CLEAN_COLUMNS:
        if col not in base.columns:
            base[col] = np.nan

    base["raw_funding_valid"] = base["funding_rate"].notna()
    base["is_funding_timestamp"] = base["raw_funding_valid"]
    base["funding_rate"] = base["funding_rate"].fillna(0.0)
    base["raw_trade_valid"] = base[["trade_open", "trade_high", "trade_low", "trade_close"]].notna().all(axis=1)
    base["raw_mark_valid"] = base[["mark_open", "mark_high", "mark_low", "mark_close"]].notna().all(axis=1)
    base["raw_bookticker_valid"] = base["book_spread_bps_median"].notna()
    base["symbol_tradeable"] = base["raw_trade_valid"] & base["raw_mark_valid"]
    base["isolated_interpolated_mark_gap"] = _mark_interpolation_flags(
        base, int(config.data["formation"]["max_consecutive_price_gap_hours"])
    )
    interp_cols = ["mark_open", "mark_high", "mark_low", "mark_close"]
    base.loc[base["isolated_interpolated_mark_gap"], interp_cols] = (
        base[interp_cols].interpolate(method="linear", limit=3, limit_area="inside").loc[base["isolated_interpolated_mark_gap"]]
    )
    base["valid_for_signal"] = base["raw_mark_valid"] & base["symbol_tradeable"]
    base["valid_for_execution"] = base["raw_trade_valid"] & base["symbol_tradeable"]
    base["valid_for_formation_price"] = base["raw_mark_valid"] | base["isolated_interpolated_mark_gap"]
    base["valid_for_formation_spread"] = base["raw_bookticker_valid"]
    base = base[CLEAN_COLUMNS]
    clean_dir.mkdir(parents=True, exist_ok=True)
    base.to_parquet(clean_dir / f"{symbol}_1h.parquet", index=False)
    return base


def normalize_all(config: LockedConfig, raw_dir: Path | None = None, clean_dir: Path | None = None) -> None:
    raw_dir = resolve_raw_dir(raw_dir)
    clean_dir = resolve_clean_dir(clean_dir)
    for symbol in config.data["symbols"]:
        normalize_symbol(config, symbol, raw_dir=raw_dir, clean_dir=clean_dir)
