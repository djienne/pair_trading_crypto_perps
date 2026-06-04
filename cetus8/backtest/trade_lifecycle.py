from __future__ import annotations

import math


def time_stop_hours(half_life_hours: float, min_hours: int, max_hours: int, multiplier: float) -> int:
    return int(min(max_hours, max(min_hours, math.ceil(multiplier * half_life_hours))))
