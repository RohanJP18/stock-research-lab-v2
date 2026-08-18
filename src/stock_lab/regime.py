from __future__ import annotations

from dataclasses import dataclass

from stock_lab.data import PriceHistory
from stock_lab.models import MarketRegime, RunConfig


@dataclass
class RegimeClassifier:
    config: RunConfig

    def classify(self, histories: PriceHistory) -> MarketRegime:
        symbol = self.config.benchmark_symbol
        if symbol not in histories:
            symbol = "SPY" if "SPY" in histories else next(iter(histories))

        close = histories[symbol]["Close"].dropna()
        latest = float(close.iloc[-1])
        ma20 = float(close.tail(20).mean())
        ma50 = float(close.tail(min(50, len(close))).mean())
        window = min(60, len(close) - 1)
        return_60d = float(close.iloc[-1] / close.iloc[-window - 1] - 1.0)

        if return_60d < -0.08 or (latest < ma20 and latest < ma50 and return_60d < -0.03):
            label = "risk_off"
        elif latest < ma20 or return_60d < 0.0:
            label = "weak"
        elif latest > ma20 and latest > ma50 and return_60d > 0.05:
            label = "strong"
        else:
            label = "neutral"

        return MarketRegime(
            label=label,
            max_deployment=self.config.regime_deployment_caps[label],
            reason=(
                f"{symbol}: 60d return {return_60d:.2%}, latest "
                f"{'above' if latest > ma20 else 'below'} 20dma and "
                f"{'above' if latest > ma50 else 'below'} 50dma."
            ),
        )
