from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Mapping, Optional

import numpy as np
import pandas as pd

from stock_lab.account_risk import AccountRiskGuard
from stock_lab.audit import build_run_audit
from stock_lab.catalyst_feed import CatalystFeed
from stock_lab.data import DataProvider, PriceHistory, validate_price_history
from stock_lab.execution import ExecutionGate
from stock_lab.final_risk_gate import FinalRiskGate
from stock_lab.models import (
    CandidateScore,
    CatalystRecord,
    ExitRules,
    MarketRegime,
    PortfolioSnapshot,
    ProposedOrder,
    ResearchReport,
    RunConfig,
)
from stock_lab.portfolio_risk import build_portfolio_risk_summary
from stock_lab.position_monitor import PositionMonitor
from stock_lab.report_validator import validate_report
from stock_lab.strategy_sweep import LeveragedParameterSweeper
from stock_lab.trade_journal import TradeJournal
from stock_lab.trading_calendar import TradingCalendar


@dataclass
class LeveragedETFConfig:
    universe: list[str] = field(
        default_factory=lambda: [
            "TQQQ",
            "QLD",
            "UPRO",
            "SPXL",
            "SOXL",
            "USD",
            "TECL",
            "FNGU",
            "BULZ",
            "WEBL",
            "LABU",
            "UDOW",
            "TNA",
            "URTY",
        ]
    )
    benchmark_symbol: str = "QQQ"
    secondary_benchmark_symbol: str = "SPY"
    lookback_days: int = 180
    min_score: float = 70.0
    target_positions: int = 2
    max_position_dollars: float = 75.0
    max_total_deployment: float = 150.0
    cash_reserve_pct: float = 0.20
    allow_weak_regime: bool = False
    max_hold_days: int = 3
    hard_stop_pct: float = -0.05
    take_profit_trim_pct: float = 0.10
    event_scores: Mapping[str, float] = field(default_factory=dict)
    require_fresh_data: bool = False

    def as_run_config(self) -> RunConfig:
        return RunConfig(
            universe=list(self.universe),
            first_week_budget=self.max_total_deployment,
            max_position_dollars=self.max_position_dollars,
            target_positions=self.target_positions,
            min_score=self.min_score,
            lookback_days=self.lookback_days,
            benchmark_symbol=self.benchmark_symbol,
            cash_reserve_pct=self.cash_reserve_pct,
            require_fresh_data=self.require_fresh_data,
            regime_deployment_caps={
                "strong": self.max_total_deployment,
                "neutral": min(100.0, self.max_total_deployment),
                "weak": 50.0 if self.allow_weak_regime else 0.0,
                "risk_off": 0.0,
            },
        )


@dataclass
class LeveragedSetup:
    symbol: str
    score: float
    trend: float
    recovery: float
    discount: float
    event: float
    risk_liquidity: float
    status: str
    reason: str
    exit_rules: ExitRules
    walk_forward_return: Optional[float] = None
    walk_forward_max_drawdown: Optional[float] = None
    walk_forward_trades: int = 0
    backtest_engine: str = "simple"
    sharpe_ratio: float = 0.0
    win_rate: float = 0.0
    profit_factor: float = 0.0
    exposure_time: float = 0.0
    benchmark_return: float = 0.0
    excess_return: float = 0.0
    positive_window_ratio: float = 0.0
    avg_window_return: float = 0.0
    worst_window_return: float = 0.0
    backtest_analytics: dict[str, object] = field(default_factory=dict)
    validation_status: str = "unknown"
    validation_reason: str = ""
    catalyst_record: CatalystRecord = field(default_factory=CatalystRecord)

    def backtest_engine_label(self) -> str:
        if self.backtest_engine == "vectorbt":
            return "VectorBT"
        if self.backtest_engine == "simple_walk_forward":
            return "simple"
        return self.backtest_engine


class LeveragedTacticalEngine:
    def __init__(
        self,
        config: LeveragedETFConfig,
        data_provider: DataProvider,
        trade_journal_path: Optional[Path] = None,
        catalyst_feed_path: Optional[Path] = None,
    ):
        self.config = config
        self.data_provider = data_provider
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
        symbols = self._data_symbols()
        histories = self.data_provider.get_price_history(symbols, self.config.lookback_days)
        validate_price_history(histories, min_latest_date=self._required_latest_session())
        catalyst_records = self._catalyst_records()

        regime = self._classify_regime(histories)
        setups = [
            self._score_symbol(symbol, histories, regime, catalyst_records)
            for symbol in self.config.universe
            if symbol in histories
        ]
        setups = self._annotate_backtests(setups, histories)
        setups = self._apply_backtest_gates(setups)
        candidates = [self._to_candidate(setup) for setup in sorted(setups, key=lambda item: item.score, reverse=True)]
        proposed_slate = self._build_proposals(setups, portfolio, regime)
        portfolio_risk = build_portfolio_risk_summary(proposed_slate, portfolio, histories)
        portfolio_risk = self._apply_account_risk(portfolio_risk, portfolio)
        risk_decision = self.final_risk_gate.apply(proposed_slate, portfolio_risk)
        proposals = risk_decision.accepted
        position_reviews = PositionMonitor(leveraged=True).review(portfolio.positions, histories, regime)
        strategy_sweep = self._strategy_sweep(setups, histories)
        audit = build_run_audit(
            histories,
            engine="leveraged",
            allocation_model="score_bucket",
            config=asdict(self.config),
            extra={
                "backtest_engine": "vectorbt_or_simple_fallback",
                **self._audit_extra(catalyst_records),
            },
        )
        approval_phrase = (
            self.gate.expected_approval_phrase(
                proposals,
                run_fingerprint=str(audit["run_fingerprint"]),
            )
            if proposals
            else "No orders proposed"
        )

        notes = [
            "Leveraged ETF tactical sleeve; research report only.",
            "Daily-reset products are intended for short-term tactical use and can decay in volatile sideways markets.",
            "No real orders should be placed without fresh broker review and exact user confirmation.",
            "Signals are frozen until enough reviewed trades exist; trade outcomes should update the journal, not live weights.",
        ]
        if regime.label in {"weak", "risk_off"} and not self.config.allow_weak_regime:
            notes.append("New long leveraged ETF entries are blocked in weak/risk-off regimes by default.")

        report = ResearchReport(
            config=self.config.as_run_config(),
            portfolio=portfolio,
            candidates=candidates,
            proposals=proposals,
            execution_approval_phrase=approval_phrase,
            notes=notes,
            market_regime=regime,
            audit=audit,
            portfolio_risk=portfolio_risk,
            position_reviews=position_reviews,
            strategy_sweep=strategy_sweep,
            trade_journal_summary=self._trade_journal_summary(),
            risk_gate=risk_decision.to_dict(),
            discovery=discovery_summary or {},
        )

        validate_report(report)

        if output_path is not None:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")

        return report

    def _data_symbols(self) -> list[str]:
        symbols = [self.config.benchmark_symbol, self.config.secondary_benchmark_symbol]
        for symbol in self.config.universe:
            if symbol not in symbols:
                symbols.append(symbol)
        return symbols

    def _classify_regime(self, histories: PriceHistory) -> MarketRegime:
        symbol = self.config.benchmark_symbol if self.config.benchmark_symbol in histories else self.config.secondary_benchmark_symbol
        close = histories[symbol]["Close"].dropna()
        latest = float(close.iloc[-1])
        ma20 = float(close.tail(20).mean())
        ma50 = float(close.tail(50).mean())
        ret20 = self._window_return(close, 20)
        ret60 = self._window_return(close, 60)

        if ret60 < -0.08 or (latest < ma20 and latest < ma50 and ret20 < -0.03):
            label = "risk_off"
        elif latest < ma20 or latest < ma50 or ret60 < 0.0:
            label = "weak"
        elif latest > ma20 and latest > ma50 and ret20 > 0.03 and ret60 > 0.05:
            label = "strong"
        else:
            label = "neutral"

        cap = self.config.as_run_config().regime_deployment_caps[label]
        return MarketRegime(
            label=label,
            max_deployment=cap,
            reason=(
                f"{symbol}: 20d return {ret20:.2%}, 60d return {ret60:.2%}, latest "
                f"{'above' if latest > ma20 else 'below'} 20dma and "
                f"{'above' if latest > ma50 else 'below'} 50dma."
            ),
        )

    def _score_symbol(
        self,
        symbol: str,
        histories: PriceHistory,
        regime: MarketRegime,
        catalyst_records: Mapping[str, CatalystRecord] | None = None,
    ) -> LeveragedSetup:
        close = histories[symbol]["Close"].dropna()
        volume = histories[symbol]["Volume"].reindex(close.index).fillna(0.0)
        returns = close.pct_change().dropna()
        latest = float(close.iloc[-1])
        ma5 = float(close.tail(5).mean())
        ma20 = float(close.tail(20).mean())
        ma50 = float(close.tail(50).mean())
        ret3 = self._window_return(close, 3)
        ret5 = self._window_return(close, 5)
        ret20 = self._window_return(close, 20)
        ret60 = self._window_return(close, 60)
        high20 = float(close.tail(20).max())
        high60 = float(close.tail(60).max())
        drawdown60 = latest / high60 - 1.0 if high60 > 0 else 0.0
        discount20 = max(0.0, 1.0 - latest / high20) if high20 > 0 else 0.0
        discount60 = max(0.0, 1.0 - latest / high60) if high60 > 0 else 0.0
        vol20 = float(returns.tail(20).std() * np.sqrt(252)) if len(returns) else 2.0
        avg_dollar_volume = float((close * volume).tail(20).mean())

        trend = self._clamp(45.0 + 220.0 * ret20 + 90.0 * ret5 + (15.0 if latest > ma20 else 0.0) + (15.0 if latest > ma50 else 0.0))
        recovery = self._clamp(40.0 + (18.0 if ret3 > 0 else -12.0) + (18.0 if ret5 > 0 else -12.0) + (18.0 if latest > ma5 else -8.0) + (16.0 if latest > ma20 else -10.0))
        discount = self._clamp(35.0 + 170.0 * min(discount20, 0.18) + 100.0 * min(discount60, 0.35))
        catalyst_records = catalyst_records or {}
        catalyst_record = catalyst_records.get(symbol, CatalystRecord())
        event_default = catalyst_record.score() if symbol in catalyst_records else 50.0
        event = self._clamp(self.config.event_scores.get(symbol, event_default))
        liquidity = 100.0 if avg_dollar_volume >= 250_000_000 else 80.0 if avg_dollar_volume >= 75_000_000 else 55.0 if avg_dollar_volume >= 20_000_000 else 25.0
        risk_liquidity = self._clamp(liquidity - 45.0 * max(0.0, vol20 - 0.65) - 50.0 * max(0.0, abs(drawdown60) - 0.25))

        falling_knife = (
            (ret5 < -0.07 and latest < ma5)
            or (ret20 < -0.12 and latest < ma20)
            or (drawdown60 < -0.35 and (latest <= ma20 or ret20 <= 0.0))
            or (latest < ma20 and latest < ma50 and ret3 <= 0.0)
        )
        score = (
            0.30 * trend
            + 0.25 * recovery
            + 0.15 * discount
            + 0.15 * event
            + 0.15 * risk_liquidity
        )

        if falling_knife:
            status = "avoid"
            reason = "Falling knife: discount exists but recovery confirmation is missing."
        elif regime.label in {"risk_off", "weak"} and not self.config.allow_weak_regime:
            status = "watch"
            reason = f"Setup blocked because market regime is {regime.label}."
        elif score >= self.config.min_score and latest > ma5 and latest > ma20 and ret3 > 0.0:
            status = "buy_candidate"
            reason = "Discount plus recovery: price has reclaimed short-term trend with positive recent momentum."
        elif score >= 60.0:
            status = "watch"
            reason = "Interesting setup, but one or more entry gates remain incomplete."
        else:
            status = "avoid"
            reason = "Score below tactical threshold."

        return LeveragedSetup(
            symbol=symbol,
            score=round(float(score), 2),
            trend=round(trend, 2),
            recovery=round(recovery, 2),
            discount=round(discount, 2),
            event=round(event, 2),
            risk_liquidity=round(risk_liquidity, 2),
            status=status,
            reason=reason,
            exit_rules=ExitRules(
                hard_stop_pct=self.config.hard_stop_pct,
                take_profit_trim_pct=self.config.take_profit_trim_pct,
                max_hold_days_without_gain=self.config.max_hold_days,
                min_catalyst_score=60.0,
                technical_exit="close_below_5dma_or_vwap_failure",
                regime_exit="weak_or_risk_off",
            ),
            catalyst_record=catalyst_record,
        )

    def _annotate_backtests(self, setups: list[LeveragedSetup], histories: PriceHistory) -> list[LeveragedSetup]:
        try:
            return self._annotate_vectorbt(setups, histories)
        except RuntimeError:
            return self._annotate_simple_walk_forward(setups, histories)

    def _annotate_vectorbt(self, setups: list[LeveragedSetup], histories: PriceHistory) -> list[LeveragedSetup]:
        from stock_lab.vectorbt_backtest import VectorBTLeveragedBacktester

        backtester = VectorBTLeveragedBacktester(self.config)
        for setup in setups:
            result = backtester.run_symbol(setup.symbol, histories[setup.symbol])
            setup.backtest_engine = result.engine
            setup.walk_forward_return = result.total_return
            setup.walk_forward_max_drawdown = result.max_drawdown
            setup.walk_forward_trades = result.total_trades
            setup.sharpe_ratio = result.sharpe_ratio
            setup.win_rate = result.win_rate
            setup.profit_factor = result.profit_factor
            setup.exposure_time = result.exposure_time
            setup.benchmark_return = result.benchmark_return
            setup.excess_return = result.excess_return
            setup.validation_status = result.validation_status
            setup.validation_reason = result.validation_reason
            setup.positive_window_ratio = result.positive_window_ratio
            setup.avg_window_return = result.avg_window_return
            setup.worst_window_return = result.worst_window_return
            setup.backtest_analytics = result.analytics
        return setups

    def _annotate_simple_walk_forward(self, setups: list[LeveragedSetup], histories: PriceHistory) -> list[LeveragedSetup]:
        by_symbol = {setup.symbol: setup for setup in setups}
        for symbol, setup in by_symbol.items():
            close = histories[symbol]["Close"].dropna()
            if len(close) < 75:
                continue
            returns = []
            drawdowns = []
            trades = 0
            for idx in range(60, len(close) - self.config.max_hold_days):
                past = close.iloc[:idx]
                if not self._historical_entry_signal(past):
                    continue
                entry = float(close.iloc[idx])
                future = close.iloc[idx + 1 : idx + 1 + self.config.max_hold_days]
                if future.empty:
                    continue
                path_returns = future / entry - 1.0
                exit_return = float(path_returns.iloc[-1])
                stop_hits = path_returns[path_returns <= self.config.hard_stop_pct]
                target_hits = path_returns[path_returns >= self.config.take_profit_trim_pct]
                if not stop_hits.empty and (target_hits.empty or stop_hits.index[0] <= target_hits.index[0]):
                    exit_return = self.config.hard_stop_pct
                elif not target_hits.empty:
                    exit_return = self.config.take_profit_trim_pct
                returns.append(exit_return)
                drawdowns.append(float(path_returns.min()))
                trades += 1
            if returns:
                setup.backtest_engine = "simple_walk_forward"
                setup.walk_forward_return = round(float(np.mean(returns)), 4)
                setup.walk_forward_max_drawdown = round(float(min(drawdowns)), 4)
                setup.walk_forward_trades = trades
        return setups

    def _apply_backtest_gates(self, setups: list[LeveragedSetup]) -> list[LeveragedSetup]:
        for setup in setups:
            if setup.validation_status != "fail":
                continue
            setup.status = "avoid"
            validation_reason = setup.validation_reason
            if not validation_reason.startswith("Backtest validation failed"):
                validation_reason = f"Backtest validation failed: {validation_reason}"
            setup.reason = f"{setup.reason} {validation_reason}"
        return setups

    def _historical_entry_signal(self, close: pd.Series) -> bool:
        if len(close) < 60:
            return False
        latest = float(close.iloc[-1])
        ma5 = float(close.tail(5).mean())
        ma20 = float(close.tail(20).mean())
        ret3 = self._window_return(close, 3)
        ret20 = self._window_return(close, 20)
        high60 = float(close.tail(60).max())
        drawdown60 = latest / high60 - 1.0 if high60 > 0 else 0.0
        return ret3 > 0.0 and ret20 > -0.08 and latest > ma5 and latest > ma20 and drawdown60 > -0.30

    def _to_candidate(self, setup: LeveragedSetup) -> CandidateScore:
        if setup.walk_forward_return is not None:
            thesis = (
                f"{setup.symbol} leveraged ETF tactical setup ({setup.status}): {setup.reason} "
                f"{setup.backtest_engine_label()} walk-forward total return {setup.walk_forward_return:.2%}, "
                f"max drawdown {setup.walk_forward_max_drawdown:.2%}, win rate {setup.win_rate:.1%}, "
                f"profit factor {setup.profit_factor:.2f}, excess vs buy-and-hold {setup.excess_return:.2%}, "
                f"trades {setup.walk_forward_trades}; validation={setup.validation_status}."
            )
        else:
            thesis = f"{setup.symbol} leveraged ETF tactical setup ({setup.status}): {setup.reason}"
        invalidation = (
            f"{setup.reason} Invalidate at hard stop {setup.exit_rules.hard_stop_pct:.0%}, "
            f"{setup.exit_rules.technical_exit}, or regime={setup.exit_rules.regime_exit}."
        )
        return CandidateScore(
            symbol=setup.symbol,
            score=setup.score,
            momentum=setup.trend,
            catalyst=setup.event,
            quality=setup.recovery,
            technical=100.0 if setup.status == "buy_candidate" else 65.0 if setup.status == "watch" else 45.0,
            regime_fit=85.0 if setup.status == "buy_candidate" else 45.0,
            risk_liquidity=setup.risk_liquidity,
            thesis=thesis,
            invalidation=invalidation,
            exit_plan=setup.exit_rules.summary(),
            backtest_return=setup.walk_forward_return,
            backtest_max_drawdown=setup.walk_forward_max_drawdown,
            backtest_trades=setup.walk_forward_trades,
            backtest_win_rate=setup.win_rate,
            backtest_profit_factor=setup.profit_factor,
            backtest_excess_return=setup.excess_return,
            backtest_positive_window_ratio=setup.positive_window_ratio,
            backtest_avg_window_return=setup.avg_window_return,
            backtest_worst_window_return=setup.worst_window_return,
            backtest_analytics=setup.backtest_analytics,
            validation_status=setup.validation_status,
            validation_reason=setup.validation_reason,
            sector="Leveraged ETF",
            correlation_group=self._correlation_group(setup.symbol),
            catalyst_record=setup.catalyst_record,
            exit_rules=setup.exit_rules,
        )

    def _build_proposals(
        self,
        setups: list[LeveragedSetup],
        portfolio: PortfolioSnapshot,
        regime: MarketRegime,
    ) -> list[ProposedOrder]:
        if regime.max_deployment <= 0:
            return []
        reserve = portfolio.account_value * self.config.cash_reserve_pct
        budget = min(
            self.config.max_total_deployment,
            regime.max_deployment,
            portfolio.buying_power,
            max(0.0, portfolio.cash - reserve),
        )
        if budget <= 0:
            return []

        proposals = []
        used_groups = set()
        for setup in sorted(setups, key=lambda item: item.score, reverse=True):
            if setup.status != "buy_candidate" or setup.score < self.config.min_score:
                continue
            group = self._correlation_group(setup.symbol)
            if group in used_groups:
                continue
            remaining = budget - sum(order.dollar_amount for order in proposals)
            if remaining < 25.0:
                break
            amount = min(self._bucket_size(setup.score), self.config.max_position_dollars, remaining)
            proposals.append(
                ProposedOrder(
                    symbol=setup.symbol,
                    side="buy",
                    dollar_amount=round(amount, 2),
                    order_type="market",
                    thesis=f"{setup.symbol} tactical leveraged ETF entry: {setup.reason}",
                    invalidation=(
                        f"Invalidate {setup.symbol} at {setup.exit_rules.hard_stop_pct:.0%}, "
                        f"{setup.exit_rules.technical_exit}, or regime={setup.exit_rules.regime_exit}."
                    ),
                    exit_plan=setup.exit_rules.summary(),
                    score=setup.score,
                    sector="Leveraged ETF",
                    correlation_group=group,
                    exit_rules=setup.exit_rules,
                )
            )
            used_groups.add(group)
            if len(proposals) >= self.config.target_positions:
                break
        return proposals

    def _strategy_sweep(self, setups: list[LeveragedSetup], histories: PriceHistory) -> dict[str, object]:
        sweeper = LeveragedParameterSweeper(
            hold_days=[2, self.config.max_hold_days, 5],
            hard_stops=[self.config.hard_stop_pct],
            take_profits=[self.config.take_profit_trim_pct],
        )
        symbols = [setup.symbol for setup in sorted(setups, key=lambda item: item.score, reverse=True)[:3]]
        analyzed = []
        for symbol in symbols:
            try:
                analyzed.append(sweeper.summarize(symbol, histories[symbol], self.config, top_n=3))
            except RuntimeError:
                continue
        return {
            "purpose": "Compare nearby leveraged ETF exit/hold variants without changing live production rules.",
            "symbols_analyzed": analyzed,
        }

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

    def _required_latest_session(self) -> str | None:
        if not self.config.require_fresh_data:
            return None
        return str(TradingCalendar().session_state().get("last_completed_session") or "")

    def _catalyst_records(self) -> dict[str, CatalystRecord]:
        if not self.catalyst_feed_path:
            return {}
        return CatalystFeed.from_json(self.catalyst_feed_path).records_by_symbol()

    def _audit_extra(self, catalyst_records: Mapping[str, CatalystRecord]) -> dict[str, object]:
        if not self.catalyst_feed_path:
            return {}
        return {
            "catalyst_feed_path": str(self.catalyst_feed_path),
            "catalyst_feed_symbols": sorted(catalyst_records),
        }

    def _bucket_size(self, score: float) -> float:
        if score >= 85.0:
            return 75.0
        if score >= 78.0:
            return 50.0
        return 25.0

    def _correlation_group(self, symbol: str) -> str:
        groups = {
            "TQQQ": "nasdaq_growth",
            "QLD": "nasdaq_growth",
            "TECL": "nasdaq_growth",
            "ROM": "nasdaq_growth",
            "FNGU": "mega_cap_growth",
            "BULZ": "mega_cap_growth",
            "SOXL": "semiconductors",
            "USD": "semiconductors",
            "UPRO": "sp500",
            "SPXL": "sp500",
            "UDOW": "dow",
            "WEBL": "internet",
            "LABU": "biotech",
            "TNA": "small_caps",
            "URTY": "small_caps",
        }
        return groups.get(symbol, symbol)

    def _window_return(self, close: pd.Series, window: int) -> float:
        if len(close) <= window:
            window = max(len(close) - 1, 1)
        return float(close.iloc[-1] / close.iloc[-window - 1] - 1.0)

    def _clamp(self, value: float, low: float = 0.0, high: float = 100.0) -> float:
        return max(low, min(high, float(value)))
