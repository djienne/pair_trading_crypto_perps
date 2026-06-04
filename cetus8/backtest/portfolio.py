from __future__ import annotations

from dataclasses import dataclass, field

from cetus8.constants import STARTING_CAPITAL
from cetus8.schemas import Trade


@dataclass
class Portfolio:
    cash: float = STARTING_CAPITAL
    equity: float = STARTING_CAPITAL
    open_trades: list[Trade] = field(default_factory=list)

    def open_trade(self, trade: Trade) -> None:
        self.cash -= trade.entry_fee
        self.equity -= trade.entry_fee
        self.open_trades.append(trade)

    def close_trade(self, trade: Trade) -> None:
        self.cash += trade.gross_trading_pnl - trade.exit_fee
        self.equity = self.cash
        self.open_trades = [t for t in self.open_trades if t.trade_id != trade.trade_id]
