from __future__ import annotations

from collections import defaultdict

from cetus8.schemas import Trade


def exposures_by_symbol(open_trades: list[Trade]) -> dict[str, float]:
    exposure = defaultdict(float)
    for trade in open_trades:
        for leg in trade.legs:
            exposure[leg.symbol] += leg.side * leg.entry_notional
    return dict(exposure)


def gross_exposure(open_trades: list[Trade]) -> float:
    return sum(abs(leg.entry_notional) for trade in open_trades for leg in trade.legs)


def caps_allow_entry(open_trades: list[Trade], new_exposure: dict[str, float], equity: float, cfg: dict, max_pairs: int) -> bool:
    if len(open_trades) + 1 > max_pairs:
        return False
    current = exposures_by_symbol(open_trades)
    total_gross = gross_exposure(open_trades) + sum(abs(v) for v in new_exposure.values())
    if total_gross > float(cfg["portfolio_gross_cap_equity_fraction"]) * equity:
        return False
    cap = float(cfg["per_asset_abs_exposure_cap_equity_fraction"]) * equity
    for symbol, value in new_exposure.items():
        if abs(current.get(symbol, 0.0) + value) > cap:
            return False
    return True
