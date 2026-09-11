from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from stock_lab.data import PriceHistory
from stock_lab.models import BacktestResult, CandidateScore


@dataclass
class Backtester:
    lookback_days: int = 60
    use_vectorbt: bool = True
    last_engine: str = "simple_recent_return"

    def annotate(self, candidates: list[CandidateScore], histories: PriceHistory) -> list[CandidateScore]:
        if self.use_vectorbt:
            try:
                return self._annotate_vectorbt(candidates, histories)
            except RuntimeError:
                self.last_engine = "simple_recent_return"
        by_symbol = {result.symbol: result for result in self.run(candidates, histories)}
        for candidate in candidates:
            result = by_symbol.get(candidate.symbol)
            if result:
                candidate.backtest_return = round(result.total_return, 4)
                candidate.backtest_max_drawdown = round(result.max_drawdown, 4)
        return candidates

    def _annotate_vectorbt(self, candidates: list[CandidateScore], histories: PriceHistory) -> list[CandidateScore]:
        from stock_lab.vectorbt_backtest import VectorBTStockBacktester

        self.last_engine = "vectorbt_stock"
        backtester = VectorBTStockBacktester()
        for candidate in candidates:
            if candidate.symbol not in histories:
                continue
            result = backtester.run_symbol(candidate.symbol, histories[candidate.symbol])
            candidate.backtest_return = result.total_return
            candidate.backtest_max_drawdown = result.max_drawdown
            candidate.backtest_trades = result.total_trades
            candidate.backtest_win_rate = result.win_rate
            candidate.backtest_profit_factor = result.profit_factor
            candidate.backtest_excess_return = result.excess_return
            candidate.backtest_positive_window_ratio = result.positive_window_ratio
            candidate.backtest_avg_window_return = result.avg_window_return
            candidate.backtest_worst_window_return = result.worst_window_return
            candidate.backtest_analytics = result.analytics
            candidate.validation_status = result.validation_status
            candidate.validation_reason = result.validation_reason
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
