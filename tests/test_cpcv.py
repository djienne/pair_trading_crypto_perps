from __future__ import annotations

import pandas as pd

from cetus8.diagnostics.cpcv import run_cpcv_diagnostic


def test_cpcv_produces_66_splits():
    idx = pd.date_range("2021-01-04", periods=120, freq="h", tz="UTC")
    equity = pd.DataFrame({"timestamp": idx, "hourly_return": [0.001] * 120})
    out = run_cpcv_diagnostic(equity, n_blocks=12, k=2)
    assert len(out) == 66
