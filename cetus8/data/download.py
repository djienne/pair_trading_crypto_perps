from __future__ import annotations

import csv
import io
import shutil
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import pandas as pd
import requests
from tqdm import tqdm

from cetus8.config import LockedConfig
from cetus8.constants import resolve_raw_dir
from cetus8.data.raw_manifest import RawFileRecord, file_sha256, write_manifest

BASE_ARCHIVE = "https://data.binance.vision/data/futures/um"
REST_BASE = "https://fapi.binance.com"
ARCHIVE_TYPES = {
    "trade_klines": ("monthly/klines/{symbol}/1h/{symbol}-1h-{ym}.zip", "monthly"),
    "mark_klines": ("monthly/markPriceKlines/{symbol}/1h/{symbol}-1h-{ym}.zip", "monthly"),
    "funding_rate": ("monthly/fundingRate/{symbol}/{symbol}-fundingRate-{ym}.zip", "monthly"),
    "bookticker": ("monthly/bookTicker/{symbol}/{symbol}-bookTicker-{ym}.zip", "monthly"),
}


def month_range(start: pd.Timestamp, end: pd.Timestamp) -> Iterable[str]:
    current = pd.Timestamp(year=start.year, month=start.month, day=1, tz="UTC")
    last = pd.Timestamp(year=end.year, month=end.month, day=1, tz="UTC")
    while current <= last:
        yield current.strftime("%Y-%m")
        current += pd.DateOffset(months=1)


def _download_url(url: str, dest: Path) -> bool:
    if dest.exists() and dest.stat().st_size > 0:
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    response = requests.get(url, timeout=60)
    if response.status_code == 404:
        return False
    response.raise_for_status()
    dest.write_bytes(response.content)
    return True


def _content_length(url: str) -> tuple[int, bool]:
    response = requests.head(url, timeout=10)
    if response.status_code == 404:
        return 0, False
    response.raise_for_status()
    return int(response.headers.get("Content-Length", "0")), True


def preflight_archive_size(config: LockedConfig, raw_dir: Path | None = None) -> dict[str, int | str]:
    raw_dir = resolve_raw_dir(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    start = config.ts("calendar", "data_start")
    end = config.ts("calendar", "terminal_liquidation_time")
    free = shutil.disk_usage(raw_dir).free
    existing_total = sum(path.stat().st_size for path in raw_dir.glob("*/*/*.zip") if path.exists())
    months = list(month_range(start, end))
    bookticker_sample_total = 0
    bookticker_sample_checked = 0
    for symbol in config.data["symbols"]:
        sample_rel = ARCHIVE_TYPES["bookticker"][0].format(symbol=symbol, ym="2024-01")
        size, exists = _content_length(f"{BASE_ARCHIVE}/{sample_rel}")
        bookticker_sample_checked += 1
        if exists:
            bookticker_sample_total += size
    bookticker_estimate = bookticker_sample_total * len(months)
    if bookticker_estimate > int(free * 0.90):
        return {
            "raw_dir": str(raw_dir),
            "bytes_to_download": bookticker_estimate,
            "bytes_existing": existing_total,
            "bytes_free_on_drive": free,
            "archives_missing": 0,
            "archives_checked": bookticker_sample_checked,
            "preflight_estimated": 1,
            "bookticker_sample_month_bytes": bookticker_sample_total,
        }
    urls: list[str] = []
    existing = 0
    for symbol in config.data["symbols"]:
        for data_type, (template, _) in ARCHIVE_TYPES.items():
            for ym in months:
                rel = template.format(symbol=symbol, ym=ym)
                dest = raw_dir / data_type / symbol / Path(rel).name
                if dest.exists() and dest.stat().st_size > 0:
                    existing += dest.stat().st_size
                    continue
                urls.append(f"{BASE_ARCHIVE}/{rel}")
    total = 0
    missing = 0
    checked = 0
    with ThreadPoolExecutor(max_workers=32) as executor:
        futures = [executor.submit(_content_length, url) for url in urls]
        for future in as_completed(futures):
            size, exists = future.result()
            checked += 1
            if exists:
                total += size
            else:
                missing += 1
    return {
        "raw_dir": str(raw_dir),
        "bytes_to_download": total,
        "bytes_existing": existing,
        "bytes_free_on_drive": free,
        "archives_missing": missing,
        "archives_checked": checked,
        "preflight_estimated": 0,
        "bookticker_sample_month_bytes": bookticker_sample_total,
    }


def _verify_checksum(data_path: Path, checksum_path: Path) -> None:
    if not checksum_path.exists() or checksum_path.stat().st_size == 0:
        return
    expected = checksum_path.read_text(encoding="utf-8").strip().split()[0]
    if len(expected) == 64:
        actual = file_sha256(data_path)
        if actual.lower() != expected.lower():
            raise ValueError(f"Checksum mismatch for {data_path}: expected {expected}, got {actual}")


def _zip_row_count(path: Path) -> int:
    try:
        with zipfile.ZipFile(path) as archive:
            names = [n for n in archive.namelist() if n.endswith(".csv")]
            if not names:
                return 0
            with archive.open(names[0]) as raw:
                text = io.TextIOWrapper(raw, encoding="utf-8")
                return sum(1 for _ in csv.reader(text))
    except zipfile.BadZipFile:
        return 0


def download_archives(
    config: LockedConfig, raw_dir: Path | None = None, preflight: dict[str, int | str] | None = None
) -> list[RawFileRecord]:
    raw_dir = resolve_raw_dir(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    preflight = preflight or preflight_archive_size(config, raw_dir)
    if int(preflight["bytes_to_download"]) > int(int(preflight["bytes_free_on_drive"]) * 0.90):
        raise RuntimeError(
            "Insufficient free disk for locked Binance archive download: "
            f"need {preflight['bytes_to_download']} bytes, "
            f"free {preflight['bytes_free_on_drive']} bytes"
        )
    start = config.ts("calendar", "data_start")
    end = config.ts("calendar", "terminal_liquidation_time")
    records: list[RawFileRecord] = []
    jobs = [
        (symbol, data_type, ym)
        for symbol in config.data["symbols"]
        for data_type in ARCHIVE_TYPES
        for ym in month_range(start, end)
    ]
    for symbol, data_type, ym in tqdm(jobs, desc="download-data"):
        template, _ = ARCHIVE_TYPES[data_type]
        rel = template.format(symbol=symbol, ym=ym)
        url = f"{BASE_ARCHIVE}/{rel}"
        dest = raw_dir / data_type / symbol / Path(rel).name
        if not _download_url(url, dest):
            continue
        checksum_url = f"{url}.CHECKSUM"
        checksum_path = Path(f"{dest}.CHECKSUM")
        _download_url(checksum_url, checksum_path)
        _verify_checksum(dest, checksum_path)
        records.append(
            RawFileRecord(
                source=url,
                symbol=symbol,
                data_type=data_type,
                start_ts=f"{ym}-01 00:00:00+00:00",
                end_ts="",
                downloaded_at=datetime.now(timezone.utc).isoformat(),
                file_size_bytes=dest.stat().st_size,
                sha256=file_sha256(dest),
                row_count=_zip_row_count(dest),
                path=str(dest),
            )
        )
    write_manifest(records, raw_dir)
    return records


def fetch_exchange_info(out_dir: Path | None = None) -> Path:
    out_dir = resolve_raw_dir(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / "exchangeInfo.json"
    response = requests.get(f"{REST_BASE}/fapi/v1/exchangeInfo", timeout=30)
    response.raise_for_status()
    dest.write_text(response.text, encoding="utf-8")
    return dest
