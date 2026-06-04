from __future__ import annotations

from cetus8.strategy.sizing import gross_notional, leg_notionals


def test_gross_notional_cap():
    cfg = {
        "pair_gross_cap_equity_fraction": 0.25,
        "pair_var_budget_equity_fraction": 0.006,
        "var_confidence_z": 2.33,
    }
    assert gross_notional(1_000_000, 0.001, cfg) == 250_000
    na, nb = leg_notionals(1000, 3)
    assert na == 250
    assert nb == 750
