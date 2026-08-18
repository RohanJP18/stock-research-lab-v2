from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from stock_lab.allocation import ScoreBucketAllocator
from stock_lab.backtest import Backtester
from stock_lab.data import DataProvider
from stock_lab.execution import ExecutionGate
from stock_lab.learning import SignalWeightLearner
from stock_lab.models import PortfolioSnapshot, ResearchReport, RunConfig
from stock_lab.regime import RegimeClassifier
from stock_lab.risk import RiskManager
from stock_lab.signals import SignalScorer


class StockResearchEngine:
    def __init__(
        self,
        config: RunConfig,
        data_provider: DataProvider,
        learner: SignalWeightLearner | None = None,
    ):
        self.config = config
        self.data_provider = data_provider
        self.learner = learner or SignalWeightLearner()
        self.scorer = SignalScorer(weights=self.learner.weights)
        self.backtester = Backtester()
        self.risk = RiskManager(config)
        self.regime = RegimeClassifier(config)
        self.allocator = ScoreBucketAllocator(config)
        self.gate = ExecutionGate()

    def run(
        self,
        portfolio: PortfolioSnapshot,
        output_path: Optional[Path] = None,
    ) -> ResearchReport:
        histories = self.data_provider.get_price_history(
            self.config.universe,
            lookback_days=self.config.lookback_days,
        )
        market_regime = self.regime.classify(histories)
        regime_score = {"strong": 85.0, "neutral": 70.0, "weak": 45.0, "risk_off": 0.0}[market_regime.label]
        candidates = self.scorer.score(histories, regime_score=regime_score)
        candidates = self.backtester.annotate(candidates, histories)
        eligible = [candidate for candidate in candidates if candidate.score >= self.config.min_score]
        reserve = portfolio.account_value * self.config.cash_reserve_pct
        budget = min(
            self.config.first_week_budget,
            portfolio.buying_power,
            max(0.0, portfolio.cash - reserve),
        )
        allocations = self.allocator.allocate(
            eligible,
            total_budget=budget,
            regime=market_regime,
        )
        allocation_rank = {symbol: idx for idx, symbol in enumerate(allocations)}
        allocated_candidates = sorted(
            [candidate for candidate in eligible if candidate.symbol in allocations],
            key=lambda item: allocation_rank[item.symbol],
        )
        proposals = self.risk.build_order_slate(
            allocated_candidates,
            portfolio,
            allocations=allocations,
        )
        approval_phrase = self.gate.expected_approval_phrase(proposals) if proposals else "No orders proposed"

        report = ResearchReport(
            config=self.config,
            portfolio=portfolio,
            candidates=candidates,
            proposals=proposals,
            execution_approval_phrase=approval_phrase,
            notes=[
                "Dry-run research report only.",
                "Real orders require exact approval before Robinhood placement.",
                "Production signal weights are frozen; learning changes remain shadow suggestions until review.",
            ],
            market_regime=market_regime,
        )

        if output_path is not None:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")

        return report
