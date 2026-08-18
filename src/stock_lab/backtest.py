from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from stock_lab.data import PriceHistory
from stock_lab.models import BacktestResult, CandidateScore


@dataclass
class Backtester:
    lookback_days: int = 60

    def annotate(self, candidates: list[CandidateScore], histories: PriceHistory) -> list[CandidateScore]:
        by_symbol = {result.symbol: result for result in self.run(candidates, histories)}
        for candidate in candidates:
            result = by_symbol.get(candidate.symbol)
            if result:
                candidate.backtest_return = round(result.total_return, 4)
                candidate.backtest_max_drawdown = round(result.max_drawdown, 4)
        return candidates

    def run(self, candidates: list[CandidateScore], histories: PriceHistory) -> list[BacktestResult]:
        results: list[BacktestResult] = []
        for candidate in candidates:
            close = histories[candidate.symbol]["Close"].dropna().tail(self.lookback_days)
            returns = close.pct_change().dropna()
            if len(close) < 2 or returns.empty:
                continue
            equity_curve = (1.0 + returns).cumprod()
            drawdown = equity_curve / equity_curve.cummax() - 1.0
            results.append(
                BacktestResult(
                    symbol=candidate.symbol,
                    total_return=float(close.iloc[-1] / close.iloc[0] - 1.0),
                    max_drawdown=float(drawdown.min()),
                    volatility=float(returns.std() * np.sqrt(252)),
                )
            )
        return results

