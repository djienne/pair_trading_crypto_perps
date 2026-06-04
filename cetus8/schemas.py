from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd


@dataclass(frozen=True)
class PairSpec:
    pair_id: str
    asset_a: str
    asset_b: str


@dataclass
class FormationResult:
    pair_id: str
    asset_a: str
    asset_b: str
    formation_time: pd.Timestamp
    selected: bool
    reason: str
    alpha_180: float | None = None
    beta_180: float | None = None
    beta_90: float | None = None
    residual_variance: float | None = None
    adf_pvalue: float | None = None
    holm_pvalue: float | None = None
    johansen_rank_one: bool | None = None
    half_life_hours: float | None = None
    spread_vol_to_cost: float | None = None
    min_median_quote_volume: float | None = None
    rank_tuple: tuple | None = None


@dataclass
class Leg:
    symbol: str
    side: int
    quantity: float
    entry_price: float
    entry_notional: float


@dataclass
class Trade:
    trade_id: int
    pair_id: str
    asset_a: str
    asset_b: str
    side: str
    entry_signal_time: pd.Timestamp
    entry_time: pd.Timestamp
    entry_equity: float
    beta_entry: float
    gross_notional: float
    half_life_hours: float
    time_stop_hours: int
    legs: list[Leg]
    entry_fee: float
    funding_pnl: float = 0.0
    exit_time: pd.Timestamp | None = None
    exit_reason: str | None = None
    exit_fee: float = 0.0
    gross_trading_pnl: float = 0.0
    net_pnl: float = 0.0
    metadata: dict = field(default_factory=dict)

    @property
    def is_open(self) -> bool:
        return self.exit_time is None

    @property
    def age_hours(self) -> int:
        if self.exit_time is None:
            return 0
        return int((self.exit_time - self.entry_time).total_seconds() // 3600)
