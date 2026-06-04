from __future__ import annotations

from cetus8.backtest.trade_lifecycle import time_stop_hours


def test_time_stop_bounds():
    assert time_stop_hours(5, 48, 240, 4) == 48
    assert time_stop_hours(100, 48, 240, 4) == 240
    assert time_stop_hours(20, 48, 240, 4) == 80
