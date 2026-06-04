from __future__ import annotations

from cetus8.schemas import Leg, Trade
from cetus8.strategy.sizing import leg_notionals


def execution_fee(notional: float, bps: float) -> float:
    return abs(float(notional)) * float(bps) / 10000.0


def build_trade(
    trade_id: int,
    pair_id: str,
    asset_a: str,
    asset_b: str,
    side: str,
    entry_signal_time,
    entry_time,
    entry_equity: float,
    beta_entry: float,
    gross_notional: float,
    half_life_hours: float,
    time_stop_hours: int,
    open_a: float,
    open_b: float,
    fee_bps: float,
) -> Trade:
    n_a, n_b = leg_notionals(gross_notional, abs(beta_entry))
    if side == "long_spread":
        side_a, side_b = 1, -1
    else:
        side_a, side_b = -1, 1
    legs = [
        Leg(asset_a, side_a, n_a / open_a, open_a, n_a),
        Leg(asset_b, side_b, n_b / open_b, open_b, n_b),
    ]
    fee = execution_fee(n_a, fee_bps) + execution_fee(n_b, fee_bps)
    return Trade(
        trade_id=trade_id,
        pair_id=pair_id,
        asset_a=asset_a,
        asset_b=asset_b,
        side=side,
        entry_signal_time=entry_signal_time,
        entry_time=entry_time,
        entry_equity=entry_equity,
        beta_entry=beta_entry,
        gross_notional=gross_notional,
        half_life_hours=half_life_hours,
        time_stop_hours=time_stop_hours,
        legs=legs,
        entry_fee=fee,
        net_pnl=-fee,
    )
