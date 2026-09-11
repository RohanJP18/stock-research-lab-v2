from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any

import pandas as pd

from stock_lab.data import PriceHistory
from stock_lab.models import ExitRules, MarketRegime, PortfolioPosition


@dataclass
class PositionMonitor:
    leveraged: bool = False
    stock_exit_rules: ExitRules = field(default_factory=ExitRules)
    leveraged_exit_rules: ExitRules = field(
        default_factory=lambda: ExitRules(
            hard_stop_pct=-0.05,
            take_profit_trim_pct=0.10,
            max_hold_days_without_gain=3,
            technical_exit="close_below_5dma",
            regime_exit="weak_or_risk_off",
        )
    )

    def review(
        self,
        positions: list[PortfolioPosition],
        histories: PriceHistory,
        market_regime: MarketRegime | None,
    ) -> list[dict[str, Any]]:
        reviews = []
        for position in positions:
            reviews.append(self._review_position(position, histories, market_regime))
        return reviews

    def _review_position(
        self,
        position: PortfolioPosition,
        histories: PriceHistory,
        market_regime: MarketRegime | None,
    ) -> dict[str, Any]:
        symbol = position.symbol.upper()
        rules = self._rules_for(position)
        base = {
            "symbol": symbol,
            "market_value": round(float(position.market_value), 2),
            "entry_price": position.entry_price,
            "opened_at": position.opened_at,
            "quantity": position.quantity,
            "sector": position.sector,
            "correlation_group": position.correlation_group,
            "exit_rules": rules.summary(),
        }
        history = histories.get(symbol)
        if history is None or history.empty or "Close" not in history:
            return {
                **base,
                "action": "review",
                "triggers": ["missing_price_history"],
                "current_price": None,
                "unrealized_return": None,
                "reason": "No price history available for position review.",
            }

        close = history["Close"].dropna().astype(float)
        if close.empty:
            return {
                **base,
                "action": "review",
                "triggers": ["missing_price_history"],
                "current_price": None,
                "unrealized_return": None,
                "reason": "No usable close prices available for position review.",
            }
        current_price = round(float(close.iloc[-1]), 4)
        if position.entry_price is None or float(position.entry_price) <= 0:
            return {
                **base,
                "action": "review",
                "triggers": ["missing_entry_price"],
                "current_price": current_price,
                "unrealized_return": None,
                "reason": "Entry price is missing, so stop/trim thresholds cannot be verified.",
            }

        unrealized_return = current_price / float(position.entry_price) - 1.0
        triggers: list[str] = []
        if unrealized_return <= rules.hard_stop_pct + 1e-9:
            triggers.append("hard_stop")
        if unrealized_return >= rules.take_profit_trim_pct - 1e-9:
            triggers.append("take_profit")
        if self._technical_exit(close, rules):
            triggers.append("technical_exit")
        if self._regime_exit(position, market_regime, rules):
            triggers.append("regime_exit")
        if self._time_stop(position, unrealized_return, rules, close):
            triggers.append("time_stop_without_gain")

        action = self._action_for(triggers)
        return {
            **base,
            "action": action,
            "triggers": triggers or ["none"],
            "current_price": current_price,
            "unrealized_return": round(float(unrealized_return), 4),
            "reason": self._reason(action, triggers, rules),
        }

    def _rules_for(self, position: PortfolioPosition) -> ExitRules:
        if self.leveraged or position.sector == "Leveraged ETF":
            return self.leveraged_exit_rules
        return self.stock_exit_rules

    def _technical_exit(self, close: pd.Series, rules: ExitRules) -> bool:
        if len(close) < 20:
            return False
        if rules.technical_exit == "close_below_5dma":
            return float(close.iloc[-1]) < float(close.tail(5).mean())
        return float(close.iloc[-1]) < float(close.tail(20).mean())

    def _regime_exit(
        self,
        position: PortfolioPosition,
        market_regime: MarketRegime | None,
        rules: ExitRules,
    ) -> bool:
        if market_regime is None:
            return False
        if rules.regime_exit == "weak_or_risk_off":
            return market_regime.label in {"weak", "risk_off"}
        return market_regime.label == rules.regime_exit

    def _time_stop(
        self,
        position: PortfolioPosition,
        unrealized_return: float,
        rules: ExitRules,
        close: pd.Series,
    ) -> bool:
        if not position.opened_at or unrealized_return > 0:
            return False
        try:
            opened = date.fromisoformat(position.opened_at)
        except ValueError:
            return False
        latest = pd.Timestamp(close.index[-1]).date()
        return (latest - opened).days >= rules.max_hold_days_without_gain

    def _action_for(self, triggers: list[str]) -> str:
        if "hard_stop" in triggers or "technical_exit" in triggers or "regime_exit" in triggers or "time_stop_without_gain" in triggers:
            return "exit"
        if "take_profit" in triggers:
            return "trim"
        return "hold"

    def _reason(self, action: str, triggers: list[str], rules: ExitRules) -> str:
        if action == "exit":
            return f"Exit review triggered by {', '.join(triggers)}. {rules.summary()}"
        if action == "trim":
            return f"Trim review triggered by {', '.join(triggers)}. {rules.summary()}"
        return f"Hold. No exit thresholds triggered. {rules.summary()}"
