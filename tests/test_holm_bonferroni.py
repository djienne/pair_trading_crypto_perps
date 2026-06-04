from __future__ import annotations

from cetus8.strategy.cointegration import holm_bonferroni


def test_holm_bonferroni_step_down_blocks_after_failure():
    out = holm_bonferroni({"a": 0.001, "b": 0.03, "c": 0.04}, alpha=0.05)
    assert out["a"][1] is True
    assert out["b"][1] is False
    assert out["c"][1] is False
