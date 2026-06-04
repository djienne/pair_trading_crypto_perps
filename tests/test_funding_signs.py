from __future__ import annotations

from cetus8.backtest.funding import funding_cashflow


def test_positive_funding_charges_longs_pays_shorts():
    assert funding_cashflow(1, 0.01, 2, 100) == -2
    assert funding_cashflow(-1, 0.01, 2, 100) == 2
