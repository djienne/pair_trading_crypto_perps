from __future__ import annotations

import pytest

from cetus8.config import load_config
from cetus8.research.pair_backtest import run_pair_backtest


def test_pair_backtest_rejects_bad_side_filter():
    cfg = load_config("configs/cetus8_locked.yaml")
    with pytest.raises(ValueError):
        run_pair_backtest(cfg, "P3", formation_mode="always", side_filter="sideways")
