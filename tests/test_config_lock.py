from __future__ import annotations

import copy

import pytest

from cetus8.config import ConfigError, load_config, validate_locked_config


def test_locked_config_loads():
    cfg = load_config("configs/cetus8_locked.yaml")
    assert cfg.data["strategy_id"] == "CETUS-8_LOCKED"
    assert len(cfg.sha256) == 64


def test_unknown_key_rejected():
    cfg = load_config("configs/cetus8_locked.yaml")
    data = copy.deepcopy(cfg.data)
    data["extra"] = 1
    with pytest.raises(ConfigError):
        validate_locked_config(data)
