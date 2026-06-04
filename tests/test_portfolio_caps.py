from __future__ import annotations

from cetus8.strategy.risk import caps_allow_entry


def test_caps_allow_entry_when_empty():
    cfg = {
        "portfolio_gross_cap_equity_fraction": 1.0,
        "per_asset_abs_exposure_cap_equity_fraction": 0.35,
    }
    assert caps_allow_entry([], {"A": 100, "B": -100}, 1000, cfg, 4)
    assert not caps_allow_entry([], {"A": 400, "B": -100}, 1000, cfg, 4)
