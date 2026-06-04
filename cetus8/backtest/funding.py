from __future__ import annotations


def funding_cashflow(side: int, funding_rate: float, quantity: float, mark_price: float) -> float:
    return -float(side) * float(funding_rate) * abs(float(quantity)) * float(mark_price)
