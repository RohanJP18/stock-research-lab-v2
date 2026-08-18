from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Mapping

import numpy as np
import pandas as pd

from stock_lab.data import PriceHistory, validate_price_history
from stock_lab.models import CandidateScore, CatalystRecord, ExitRules


DEFAULT_WEIGHTS = {
    "momentum": 0.25,
    "catalyst": 0.20,
    "quality": 0.20,
    "technical": 0.15,
    "regime_fit": 0.10,
    "risk_liquidity": 0.10,
}

DEFAULT_SYMBOL_META = {
    "NVDA": ("Technology", "ai_semis"),
    "AMD": ("Technology", "ai_semis"),
    "MSFT": ("Technology", "software_cloud"),
    "AAPL": ("Technology", "mega_cap_tech"),
    "META": ("Communication Services", "mega_cap_tech"),
    "GOOGL": ("Communication Services", "mega_cap_tech"),
    "ANET": ("Technology", "ai_networking"),
    "QQQ": ("Diversified", "growth_index"),
    "SPY": ("Diversified", "broad_market"),
}


@dataclass
class SignalScorer:
    weights: Mapping[str, float] = field(default_factory=lambda: DEFAULT_WEIGHTS.copy())

    def score(
        self,
        histories: PriceHistory,
        catalyst_scores: Mapping[str, float] | None = None,
        catalyst_records: Mapping[str, CatalystRecord] | None = None,
        regime_score: float = 70.0,
    ) -> List[CandidateScore]:
        validate_price_history(histories)
        catalyst_scores = catalyst_scores or {}
        catalyst_records = catalyst_records or {}
        scored: List[CandidateScore] = []

        for symbol, frame in histories.items():
            close = frame["Close"].dropna()
            returns = close.pct_change().dropna()
            return_20d = self._window_return(close, 20)
            return_60d = self._window_return(close, 60)
            return_120d = self._window_return(close, min(120, len(close) - 1))
            vol = float(returns.tail(60).std() * np.sqrt(252)) if len(returns) else 0.0

            momentum = self._clamp(50.0 + 260.0 * return_60d + 100.0 * return_20d)
            catalyst_record = catalyst_records.get(symbol) or self._default_catalyst_record(return_20d, return_60d)
            catalyst = self._clamp(catalyst_scores.get(symbol, catalyst_record.score()))
            quality = self._clamp(76.0 - 95.0 * vol + 35.0 * max(return_120d, 0.0))
            technical = self._technical_score(close)
            risk_liquidity = self._clamp(88.0 - 110.0 * vol)
            sector, correlation_group = DEFAULT_SYMBOL_META.get(symbol, ("Unknown", symbol))
            exit_rules = ExitRules(min_catalyst_score=50.0 if sector == "Diversified" else 60.0)

            features = {
                "momentum": momentum,
                "catalyst": catalyst,
                "quality": quality,
                "technical": technical,
                "regime_fit": regime_score,
                "risk_liquidity": risk_liquidity,
            }
            total = sum(features[name] * self.weights[name] for name in self.weights)

            scored.append(
                CandidateScore(
                    symbol=symbol,
                    score=round(float(total), 2),
                    momentum=round(momentum, 2),
                    catalyst=round(catalyst, 2),
                    quality=round(quality, 2),
                    technical=round(technical, 2),
                    regime_fit=round(regime_score, 2),
                    risk_liquidity=round(risk_liquidity, 2),
                    thesis=self._thesis(symbol, features),
                    invalidation=self._invalidation(symbol, exit_rules),
                    exit_plan=exit_rules.summary(),
                    sector=sector,
                    correlation_group=correlation_group,
                    catalyst_record=catalyst_record,
                    exit_rules=exit_rules,
                )
            )

        return sorted(scored, key=lambda item: item.score, reverse=True)

    def _technical_score(self, close: pd.Series) -> float:
        latest = float(close.iloc[-1])
        ma20 = float(close.tail(20).mean())
        ma50 = float(close.tail(min(50, len(close))).mean())
        score = 45.0
        if latest > ma20:
            score += 20.0
        if latest > ma50:
            score += 20.0
        if ma20 > ma50:
            score += 15.0
        return self._clamp(score)

    def _window_return(self, close: pd.Series, window: int) -> float:
        if len(close) <= window:
            window = max(len(close) - 1, 1)
        return float(close.iloc[-1] / close.iloc[-window - 1] - 1.0)

    def _thesis(self, symbol: str, features: Dict[str, float]) -> str:
        return (
            f"{symbol} ranks well on quality momentum with catalyst score "
            f"{features['catalyst']:.1f} and technical score {features['technical']:.1f}."
        )

    def _invalidation(self, symbol: str, exit_rules: ExitRules) -> str:
        return (
            f"Invalidate {symbol} at {exit_rules.hard_stop_pct:.0%}, "
            f"catalyst score < {exit_rules.min_catalyst_score:.0f}, "
            f"{exit_rules.technical_exit}, or regime={exit_rules.regime_exit}."
        )

    def _default_catalyst_record(self, return_20d: float, return_60d: float) -> CatalystRecord:
        sector_strength = "strong" if return_60d > 0.05 else "weak" if return_60d < -0.05 else "neutral"
        revision = 2 if return_20d > 0.05 else -1 if return_20d < -0.05 else 0
        return CatalystRecord(
            earnings_surprise="unknown",
            guidance_revision="unknown",
            analyst_revision_30d=revision,
            major_product_event=False,
            sector_strength=sector_strength,
            catalyst_age_days=14,
            source_confidence="medium",
        )

    def _clamp(self, value: float, low: float = 0.0, high: float = 100.0) -> float:
        return max(low, min(high, float(value)))
