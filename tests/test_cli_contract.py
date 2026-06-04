from __future__ import annotations

from typer.testing import CliRunner

from cetus8.cli import app


def test_validate_config_accepts_plan_positional_path():
    result = CliRunner().invoke(app, ["validate-config", "configs/cetus8_locked.yaml"])
    assert result.exit_code == 0
    assert "CETUS-8_LOCKED" in result.output


def test_locked_commands_accept_plan_config_option():
    runner = CliRunner()
    for command in ["download-data", "normalize-data", "validate-data", "run-backtest", "run-diagnostics", "build-report"]:
        result = runner.invoke(app, [command, "--help"])
        assert result.exit_code == 0
        assert "--config" in result.output
