from __future__ import annotations

import pandas as pd

from cetus8.strategy.formation import max_consecutive_false


def test_max_consecutive_false():
    mask = pd.Series([True, False, False, True, False, False, False])
    assert max_consecutive_false(mask) == 3
