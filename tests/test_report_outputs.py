from __future__ import annotations

import json
import shutil

from cetus8.reporting.report_md import build_report


def test_report_builder(tmp_path):
    (tmp_path / "metrics.json").write_text(json.dumps({"deployment_status": "NOT_DEPLOYABLE"}), encoding="utf-8")
    out = build_report(tmp_path)
    assert out.exists()
    assert "NOT_DEPLOYABLE" in out.read_text(encoding="utf-8")


def test_report_records_missing_mandatory_files(tmp_path):
    shutil.copy2("configs/cetus8_locked.yaml", tmp_path / "config_used.yaml")
    (tmp_path / "metrics.json").write_text(json.dumps({"annualized_sharpe": 2.0}), encoding="utf-8")
    (tmp_path / "exceptions.csv").write_text("", encoding="utf-8")
    build_report(tmp_path)
    metrics = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["deployment_status"] == "NOT_DEPLOYABLE"
    assert "equity_curve.csv" in metrics["missing_mandatory_files"]
