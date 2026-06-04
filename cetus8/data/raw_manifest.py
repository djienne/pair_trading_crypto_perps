from __future__ import annotations

import hashlib
import json
import re
import zipfile
import csv
import io
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd


@dataclass(frozen=True)
class RawFileRecord:
    source: str
    symbol: str
    data_type: str
    start_ts: str
    end_ts: str
    downloaded_at: str
    file_size_bytes: int
    sha256: str
    row_count: int
    path: str


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_manifest(records: list[RawFileRecord], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [asdict(record) for record in records]
    df = pd.DataFrame(rows)
    df.to_parquet(out_dir / "raw_manifest.parquet", index=False)
    (out_dir / "raw_manifest.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")


def zip_row_count(path: Path) -> int:
    try:
        with zipfile.ZipFile(path) as archive:
            names = [name for name in archive.namelist() if name.endswith(".csv")]
            if not names:
                return 0
            with archive.open(names[0]) as raw:
                text = io.TextIOWrapper(raw, encoding="utf-8")
                return sum(1 for _ in csv.reader(text))
    except zipfile.BadZipFile:
        return 0


def scan_raw_archives(raw_dir: Path) -> list[RawFileRecord]:
    records: list[RawFileRecord] = []
    pattern = re.compile(r"(\d{4}-\d{2})")
    for path in sorted(raw_dir.glob("*/*/*.zip")):
        try:
            data_type = path.parent.parent.name
            symbol = path.parent.name
            match = pattern.search(path.name)
            month = match.group(1) if match else ""
            records.append(
                RawFileRecord(
                    source="local_binance_archive",
                    symbol=symbol,
                    data_type=data_type,
                    start_ts=f"{month}-01 00:00:00+00:00" if month else "",
                    end_ts="",
                    downloaded_at="",
                    file_size_bytes=path.stat().st_size,
                    sha256=file_sha256(path),
                    row_count=zip_row_count(path),
                    path=str(path),
                )
            )
        except OSError:
            continue
    return records
