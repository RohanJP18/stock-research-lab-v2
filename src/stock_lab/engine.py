from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Optional

from stock_lab.allocation import PyPortfolioHRPAllocator, ScoreBucketAllocator
from stock_lab.account_risk import AccountRiskGuard
from stock_lab.audit import build_run_audit
from stock_lab.backtest import Backtester
from stock_lab.catalyst_feed import CatalystFeed
from stock_lab.data import DataProvider, validate_price_history
from stock_lab.execution import ExecutionGate
from stock_lab.final_risk_gate import FinalRiskGate
from stock_lab.learning import SignalWeightLearner
from stock_lab.models import CatalystRecord, PortfolioSnapshot, ResearchReport, RunConfig
from stock_lab.portfolio_risk import build_portfolio_risk_summary
from stock_lab.position_monitor import PositionMonitor
from stock_lab.regime import RegimeClassifier
from stock_lab.risk import RiskManager
from stock_lab.report_validator import validate_report
from stock_lab.signals import SignalScorer
from stock_lab.trade_journal import TradeJournal
from stock_lab.trading_calendar import TradingCalendar


class StockResearchEngine:
    def __init__(
        self,
        config: RunConfig,
        data_provider: DataProvider,
        learner: SignalWeightLearner | None = None,
        trade_journal_path: Path | None = None,
        catalyst_feed_path: Path | None = None,
    ):
        self.config = config
        self.data_provider = data_provider
        self.learner = learner or SignalWeightLearner()
        self.scorer = SignalScorer(weights=self.learner.weights)
        self.backtester = Backtester()
        self.risk = RiskManager(config)
        self.regime = RegimeClassifier(config)
        self.allocator = (
            PyPortfolioHRPAllocator(config)
            if config.allocation_model == "hrp"
            else ScoreBucketAllocator(config)
        )
        self.gate = ExecutionGate()
        self.final_risk_gate = FinalRiskGate()
        self.trade_journal_path = trade_journal_path
        self.catalyst_feed_path = catalyst_feed_path

    def run(
        self,
        portfolio: PortfolioSnapshot,
        output_path: Optional[Path] = None,
        discovery_summary: dict[str, object] | None = None,
    ) -> ResearchReport:
        histories = self.data_provider.get_price_history(
            self.config.universe,
            lookback_days=self.config.lookback_days,
        )
        validate_price_history(histories, min_latest_date=self._required_latest_session())
        catalyst_records = self._catalyst_records()
        market_regime = self.regime.classify(histories)
        regime_score = {"strong": 85.0, "neutral": 70.0, "weak": 45.0, "risk_off": 0.0}[market_regime.label]
        candidates = self.scorer.score(
            histories,
            catalyst_records=catalyst_records,
            regime_score=regime_score,
        )
        candidates = self.backtester.annotate(candidates, histories)
        eligible = [
            candidate
            for candidate in candidates
            if candidate.score >= self.config.min_score and candidate.validation_status != "fail"
        ]
        reserve = portfolio.account_value * self.config.cash_reserve_pct
        budget = min(
            self.config.first_week_budget,
            portfolio.buying_power,
            max(0.0, portfolio.cash - reserve),
        )
        if self.config.allocation_model == "hrp":
            allocations = self.allocator.allocate(
                eligible,
                histories=histories,
                total_budget=budget,
                regime=market_regime,
            )
        else:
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
        proposed_slate = self.risk.build_order_slate(
            allocated_candidates,
            portfolio,
            allocations=allocations,
        )
        portfolio_risk = build_portfolio_risk_summary(proposed_slate, portfolio, histories)
        portfolio_risk = self._apply_account_risk(portfolio_risk, portfolio)
        risk_decision = self.final_risk_gate.apply(proposed_slate, portfolio_risk)
        proposals = risk_decision.accepted
        position_reviews = PositionMonitor().review(portfolio.positions, histories, market_regime)
        audit = build_run_audit(
            histories,
            engine="stock",
            allocation_model=self.config.allocation_model,
            config=asdict(self.config),
            extra=self._audit_extra(catalyst_records),
        )
        approval_phrase = (
            self.gate.expected_approval_phrase(
                proposals,
                run_fingerprint=str(audit["run_fingerprint"]),
            )
            if proposals
            else "No orders proposed"
        )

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
            audit=audit,
            portfolio_risk=portfolio_risk,
            position_reviews=position_reviews,
            trade_journal_summary=self._trade_journal_summary(),
            risk_gate=risk_decision.to_dict(),
            discovery=discovery_summary or {},
        )

        validate_report(report)

        if output_path is not None:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")

        return report

    def _trade_journal_summary(self) -> dict[str, object]:
        if not self.trade_journal_path or not self.trade_journal_path.exists():
            return {}
        return TradeJournal.from_json(self.trade_journal_path).summary()

    def _apply_account_risk(
        self,
        portfolio_risk: dict[str, object],
        portfolio: PortfolioSnapshot,
    ) -> dict[str, object]:
        if not self.trade_journal_path or not self.trade_journal_path.exists():
            return portfolio_risk
        guard = AccountRiskGuard()
        account_risk = guard.evaluate(
            TradeJournal.from_json(self.trade_journal_path),
            account_value=portfolio.account_value,
        )
        flags = [str(flag) for flag in portfolio_risk.get("risk_flags", [])]
        for flag in account_risk.get("risk_flags", []):
            if str(flag) not in flags:
                flags.append(str(flag))
        portfolio_risk["risk_flags"] = flags
        portfolio_risk["account_risk"] = account_risk
        return portfolio_risk

    def _catalyst_records(self) -> dict[str, CatalystRecord]:
        if not self.catalyst_feed_path:
            return {}
        return CatalystFeed.from_json(self.catalyst_feed_path).records_by_symbol()

    def _audit_extra(self, catalyst_records: dict[str, CatalystRecord]) -> dict[str, object]:
        extra: dict[str, object] = {"backtest_engine": "vectorbt_stock_or_simple_fallback"}
        if self.catalyst_feed_path:
            extra.update(
                {
                    "catalyst_feed_path": str(self.catalyst_feed_path),
                    "catalyst_feed_symbols": sorted(catalyst_records),
                }
            )
        return extra

    def _required_latest_session(self) -> str | None:
        if not self.config.require_fresh_data:
            return None
        return str(TradingCalendar().session_state().get("last_completed_session") or "")
