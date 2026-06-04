from __future__ import annotations


def entry_side(z_signal: float | None, entry_abs: float) -> str | None:
    if z_signal is None:
        return None
    if z_signal <= -entry_abs:
        return "long_spread"
    if z_signal >= entry_abs:
        return "short_spread"
    return None


def exit_reason_for_z(side: str, z_signal: float | None, exit_abs: float, stop_abs: float) -> str | None:
    if z_signal is None:
        return None
    if abs(z_signal) <= exit_abs:
        return "mean_reversion"
    if side == "long_spread" and z_signal <= -stop_abs:
        return "adverse_z_stop"
    if side == "short_spread" and z_signal >= stop_abs:
        return "adverse_z_stop"
    return None
