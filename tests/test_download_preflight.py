from __future__ import annotations

import json
from pathlib import Path

from cetus8.cli import _write_download_preflight
from cetus8.config import load_config
from cetus8.data.download import preflight_archive_size


class _DiskUsage:
    free = 1_000


def test_download_preflight_uses_external_data_root(monkeypatch, tmp_path):
    cfg = load_config("configs/cetus8_locked.yaml")
    monkeypatch.setenv("CETUS8_DATA_ROOT", str(tmp_path / "external-data"))
    monkeypatch.setattr("cetus8.data.download.shutil.disk_usage", lambda path: _DiskUsage())
    monkeypatch.setattr("cetus8.data.download._content_length", lambda url: (1_000, True))

    preflight = preflight_archive_size(cfg)

    expected_raw = tmp_path / "external-data" / "raw"
    assert preflight["raw_dir"] == str(expected_raw)
    assert expected_raw.exists()
    assert preflight["preflight_estimated"] == 1


def test_download_preflight_artifact_is_written(tmp_path):
    preflight = {
        "raw_dir": str(tmp_path),
        "bytes_to_download": 123,
        "bytes_existing": 0,
        "bytes_free_on_drive": 456,
        "archives_missing": 0,
        "archives_checked": 14,
        "preflight_estimated": 1,
        "bookticker_sample_month_bytes": 123,
    }

    enriched = _write_download_preflight(preflight)
    path = Path(enriched["preflight_path"])

    assert path == tmp_path / "download_preflight.json"
    assert json.loads(path.read_text(encoding="utf-8")) == enriched
