from __future__ import annotations

from cetus8.schemas import Trade


def leg_mark_pnl(side: int, quantity: float, entry_price: float, mark_price: float) -> float:
    return float(side) * float(quantity) * (float(mark_price) - float(entry_price))


def trade_mark_pnl(trade: Trade, marks: dict[str, float]) -> float:
    pnl = 0.0
    for leg in trade.legs:
        pnl += leg_mark_pnl(leg.side, leg.quantity, leg.entry_price, marks[leg.symbol])
    return pnl
