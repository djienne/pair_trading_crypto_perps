from __future__ import annotations

import pandas as pd


def hourly_index(start: pd.Timestamp, end: pd.Timestamp) -> pd.DatetimeIndex:
    return pd.date_range(start=start, end=end, freq="h", tz="UTC")


def monday_formations(start: pd.Timestamp, end: pd.Timestamp) -> pd.DatetimeIndex:
    hours = hourly_index(start, end)
    return hours[(hours.weekday == 0) & (hours.hour == 0)]
