from __future__ import annotations

from cetus8.strategy.signals import entry_side, exit_reason_for_z


def test_entry_and_exit_signals():
    assert entry_side(-2.5, 2.25) == "long_spread"
    assert entry_side(2.5, 2.25) == "short_spread"
    assert exit_reason_for_z("long_spread", -4.0, 0.25, 3.75) == "adverse_z_stop"
    assert exit_reason_for_z("short_spread", 0.1, 0.25, 3.75) == "mean_reversion"
