from __future__ import annotations

from cetus8.constants import clean_data_dir, raw_data_dir, reports_dir, runs_dir


def test_runtime_paths_honor_external_roots(monkeypatch, tmp_path):
    data_root = tmp_path / "cetus8-data"
    runs_root = tmp_path / "cetus8-runs"
    reports_root = tmp_path / "cetus8-reports"
    monkeypatch.setenv("CETUS8_DATA_ROOT", str(data_root))
    monkeypatch.setenv("CETUS8_RUNS_DIR", str(runs_root))
    monkeypatch.setenv("CETUS8_REPORTS_DIR", str(reports_root))

    assert raw_data_dir() == data_root / "raw"
    assert clean_data_dir() == data_root / "clean"
    assert runs_dir() == runs_root
    assert reports_dir() == reports_root
