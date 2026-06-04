from __future__ import annotations

from cetus8.backtest.execution import execution_fee


def test_execution_fee_bps():
    assert execution_fee(10_000, 10) == 10
