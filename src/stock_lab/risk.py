from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Mapping, Optional

from stock_lab.models import CandidateScore, PortfolioSnapshot, ProposedOrder, RunConfig


class RiskViolation(ValueError):
    pass


@dataclass
class RiskManager:
    config: RunConfig

    def build_order_slate(
        self,
        candidates: Iterable[CandidateScore],
        portfolio: PortfolioSnapshot,
        allocations: Optional[Mapping[str, float]] = None,
    ) -> List[ProposedOrder]:
        selected = [
            candidate
            for candidate in candidates
            if candidate.score >= self.config.min_score
            and candidate.catalyst >= candidate.exit_rules.min_catalyst_score
            and candidate.validation_status != "fail"
        ][: self.config.target_positions]

        if not selected:
            return []

        for candidate in selected:
            if not candidate.invalidation or not candidate.exit_plan:
                raise RiskViolation(f"{candidate.symbol} is missing invalidation or exit plan")
            self._validate_exit_rules(candidate)

        total_budget = min(
            float(self.config.first_week_budget),
            float(portfolio.buying_power),
            float(portfolio.cash),
        )
        if total_budget <= 0:
            return []

        if allocations is None:
            amounts = self._equal_amounts(selected, total_budget)
        else:
            amounts = {symbol: round(float(amount), 2) for symbol, amount in allocations.items()}

        proposals = []
        for candidate in selected:
            amount = amounts.get(candidate.symbol, 0.0)
            if amount <= 0:
                continue
            proposals.append(
                ProposedOrder(
                    symbol=candidate.symbol,
                    side="buy",
                    dollar_amount=amount,
                    order_type="market",
                    thesis=candidate.thesis,
                    invalidation=candidate.invalidation,
                    exit_plan=candidate.exit_plan,
                    score=candidate.score,
                    sector=candidate.sector,
                    correlation_group=candidate.correlation_group,
                    exit_rules=candidate.exit_rules,
                )
            )
        self._validate(proposals, portfolio)
        return proposals

    def _equal_amounts(self, selected: List[CandidateScore], total_budget: float) -> Mapping[str, float]:
        per_position = min(
            float(self.config.max_position_dollars),
            total_budget / len(selected),
        )
        amounts = {candidate.symbol: round(per_position, 2) for candidate in selected}
        overflow = round(sum(amounts.values()) - total_budget, 2)
        if overflow > 0 and amounts:
            last_symbol = selected[-1].symbol
            amounts[last_symbol] = round(max(0.0, amounts[last_symbol] - overflow), 2)
        return amounts

    def _validate(self, proposals: List[ProposedOrder], portfolio: PortfolioSnapshot) -> None:
        total = sum(order.dollar_amount for order in proposals)
        if total > self.config.first_week_budget + 0.001:
            raise RiskViolation("Proposed slate exceeds first-week budget")
        if total > portfolio.buying_power + 0.001:
            raise RiskViolation("Proposed slate exceeds buying power")
        for order in proposals:
            if order.side != "buy":
                raise RiskViolation("Only long buys are allowed in the initial engine")
            if order.dollar_amount > self.config.max_position_dollars + 0.001:
                raise RiskViolation(f"{order.symbol} exceeds max position size")
            if not order.invalidation or not order.exit_plan:
                raise RiskViolation(f"{order.symbol} is missing exit controls")
            if order.exit_rules.hard_stop_pct >= 0:
                raise RiskViolation(f"{order.symbol} has invalid hard stop")
            if order.exit_rules.min_catalyst_score <= 0:
                raise RiskViolation(f"{order.symbol} has invalid catalyst exit threshold")

    def _validate_exit_rules(self, candidate: CandidateScore) -> None:
        rules = candidate.exit_rules
        if rules.hard_stop_pct >= 0:
            raise RiskViolation(f"{candidate.symbol} hard stop must be negative")
        if rules.take_profit_trim_pct <= 0:
            raise RiskViolation(f"{candidate.symbol} trim threshold must be positive")
        if rules.max_hold_days_without_gain <= 0:
            raise RiskViolation(f"{candidate.symbol} time stop must be positive")
        if rules.min_catalyst_score <= 0:
            raise RiskViolation(f"{candidate.symbol} catalyst threshold must be positive")
