from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Dict, List, Optional


@dataclass
class RunConfig:
    universe: List[str] = field(
        default_factory=lambda: [
            "NVDA",
            "MSFT",
            "AAPL",
            "META",
            "GOOGL",
            "AMD",
            "ANET",
            "QQQ",
            "SPY",
        ]
    )
    first_week_budget: float = 200.0
    max_position_dollars: float = 75.0
    target_positions: int = 3
    min_score: float = 70.0
    lookback_days: int = 180
    benchmark_symbol: str = "QQQ"
    cash_reserve_pct: float = 0.10
    max_sector_exposure_pct: float = 0.40
    max_correlated_exposure_pct: float = 0.50
    allocation_model: str = "score_bucket"
    require_fresh_data: bool = False
    regime_deployment_caps: Dict[str, float] = field(
        default_factory=lambda: {
            "strong": 200.0,
            "neutral": 140.0,
            "weak": 75.0,
            "risk_off": 0.0,
        }
    )
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


@dataclass
class PortfolioPosition:
    symbol: str
    market_value: float
    sector: str = "Unknown"
    correlation_group: str = "Unknown"
    entry_price: Optional[float] = None
    opened_at: str = ""
    quantity: Optional[float] = None


@dataclass
class PortfolioSnapshot:
    account_value: float
    buying_power: float
    cash: float
    equity_value: float = 0.0
    options_value: float = 0.0
    account_mask: str = "DEMO"
    positions: List[PortfolioPosition] = field(default_factory=list)


@dataclass
class CatalystRecord:
    event_type: str = "unknown"
    earnings_surprise: str = "unknown"
    guidance_revision: str = "unknown"
    analyst_revision_30d: int = 0
    major_product_event: bool = False
    sector_strength: str = "neutral"
    catalyst_age_days: int = 999
    source_confidence: str = "medium"
    source_title: str = ""
    source_url: str = ""

    def score(self) -> float:
        score = 50.0
        score += {"positive": 14.0, "neutral": 0.0, "unknown": 0.0, "negative": -16.0}.get(
            self.earnings_surprise,
            0.0,
        )
        score += {"positive": 14.0, "neutral": 0.0, "unknown": 0.0, "negative": -16.0}.get(
            self.guidance_revision,
            0.0,
        )
        score += max(-12.0, min(12.0, self.analyst_revision_30d * 3.0))
        score += 10.0 if self.major_product_event else 0.0
        score += {"strong": 10.0, "neutral": 0.0, "weak": -10.0}.get(self.sector_strength, 0.0)
        if self.catalyst_age_days <= 10:
            score += 8.0
        elif self.catalyst_age_days <= 30:
            score += 2.0
        else:
            score -= 8.0
        score += {"high": 6.0, "medium": 0.0, "low": -8.0}.get(self.source_confidence, 0.0)
        return max(0.0, min(100.0, round(score, 2)))


@dataclass
class ExitRules:
    hard_stop_pct: float = -0.07
    take_profit_trim_pct: float = 0.10
    max_hold_days_without_gain: int = 10
    min_catalyst_score: float = 60.0
    technical_exit: str = "close_below_20dma"
    regime_exit: str = "risk_off"

    def summary(self) -> str:
        return (
            f"Hard stop {self.hard_stop_pct:.0%}; trim at +{self.take_profit_trim_pct:.0%}; "
            f"exit if catalyst score < {self.min_catalyst_score:.0f}, "
            f"{self.technical_exit}, {self.regime_exit}, or no gain after "
            f"{self.max_hold_days_without_gain} trading days."
        )


@dataclass
class MarketRegime:
    label: str
    max_deployment: float
    reason: str = ""


@dataclass
class CandidateScore:
    symbol: str
    score: float
    momentum: float
    catalyst: float
    quality: float
    technical: float
    regime_fit: float
    risk_liquidity: float
    thesis: str
    invalidation: str
    exit_plan: str
    backtest_return: Optional[float] = None
    backtest_max_drawdown: Optional[float] = None
    backtest_trades: int = 0
    backtest_win_rate: float = 0.0
    backtest_profit_factor: float = 0.0
    backtest_excess_return: Optional[float] = None
    backtest_positive_window_ratio: float = 0.0
    backtest_avg_window_return: float = 0.0
    backtest_worst_window_return: float = 0.0
    backtest_analytics: Dict[str, object] = field(default_factory=dict)
    validation_status: str = "unknown"
    validation_reason: str = ""
    sector: str = "Unknown"
    correlation_group: str = "Unknown"
    catalyst_record: CatalystRecord = field(default_factory=CatalystRecord)
    exit_rules: ExitRules = field(default_factory=ExitRules)

    def feature_vector(self) -> Dict[str, float]:
        return {
            "momentum": self.momentum / 100.0,
            "catalyst": self.catalyst / 100.0,
            "quality": self.quality / 100.0,
            "technical": self.technical / 100.0,
            "regime_fit": self.regime_fit / 100.0,
            "risk_liquidity": self.risk_liquidity / 100.0,
        }


@dataclass
class ProposedOrder:
    symbol: str
    side: str
    dollar_amount: float
    order_type: str
    thesis: str
    invalidation: str
    exit_plan: str
    score: float
    time_in_force: str = "gfd"
    market_hours: str = "regular_hours"
    sector: str = "Unknown"
    correlation_group: str = "Unknown"
    exit_rules: ExitRules = field(default_factory=ExitRules)

    def approval_fragment(self) -> str:
        return f"{self.side.upper()} ${self.dollar_amount:.2f} {self.symbol}"

    def proposal_hash(self) -> str:
        payload = {
            "symbol": self.symbol,
            "side": self.side,
            "dollar_amount": round(self.dollar_amount, 2),
            "order_type": self.order_type,
            "time_in_force": self.time_in_force,
            "market_hours": self.market_hours,
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()


@dataclass
class BacktestResult:
    symbol: str
    total_return: float
    max_drawdown: float
    volatility: float


@dataclass
class ResearchReport:
    config: RunConfig
    portfolio: PortfolioSnapshot
    candidates: List[CandidateScore]
    proposals: List[ProposedOrder]
    execution_approval_phrase: str
    notes: List[str]
    market_regime: Optional[MarketRegime] = None
    audit: Dict[str, object] = field(default_factory=dict)
    portfolio_risk: Dict[str, object] = field(default_factory=dict)
    position_reviews: List[Dict[str, object]] = field(default_factory=list)
    strategy_sweep: Dict[str, object] = field(default_factory=dict)
    trade_journal_summary: Dict[str, object] = field(default_factory=dict)
    risk_gate: Dict[str, object] = field(default_factory=dict)
    discovery: Dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, object]:
        proposal_dicts = []
        for order in self.proposals:
            data = asdict(order)
            data["proposal_hash"] = order.proposal_hash()
            proposal_dicts.append(data)
        return {
            "config": asdict(self.config),
            "portfolio": asdict(self.portfolio),
            "market_regime": asdict(self.market_regime) if self.market_regime else None,
            "candidates": [asdict(candidate) for candidate in self.candidates],
            "proposals": proposal_dicts,
            "execution_approval_phrase": self.execution_approval_phrase,
            "notes": self.notes,
            "audit": self.audit,
            "portfolio_risk": self.portfolio_risk,
            "position_reviews": self.position_reviews,
            "strategy_sweep": self.strategy_sweep,
            "trade_journal_summary": self.trade_journal_summary,
            "risk_gate": self.risk_gate,
            "discovery": self.discovery,
        }
