from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from stock_lab.performance_analytics import QuantStatsAnalyzer


@dataclass
class VectorBTBacktestResult:
    symbol: str
    engine: str
    total_return: float
    max_drawdown: float
    sharpe_ratio: float
    win_rate: float
    profit_factor: float
    total_trades: int
    exposure_time: float
    benchmark_return: float
    excess_return: float
    validation_status: str
    validation_reason: str
    walk_forward_windows: list[dict[str, object]]
    positive_window_ratio: float
    avg_window_return: float
    worst_window_return: float
    analytics: dict[str, object] = field(default_factory=dict)


class VectorBTLeveragedBacktester:
    def __init__(
        self,
        config: Any,
        init_cash: float = 10_000.0,
        position_fraction: float = 0.35,
        fees: float = 0.0005,
        slippage: float = 0.001,
    ):
        self.config = config
        self.init_cash = init_cash
        self.position_fraction = position_fraction
        self.fees = fees
        self.slippage = slippage

    def run_symbol(self, symbol: str, history: pd.DataFrame) -> VectorBTBacktestResult:
        try:
            import vectorbt as vbt
        except ImportError as exc:
            raise RuntimeError("Install the backtest extra to use VectorBT: pip install -e '.[backtest]'") from exc

        close = history["Close"].dropna().astype(float)
        if len(close) < 65:
            return self._empty(symbol)

        metrics = self._run_portfolio(symbol, close, vbt)
        if metrics["total_trades"] == 0:
            return self._empty(symbol, close)

        walk_forward_windows = self._walk_forward_windows(symbol, close, vbt)
        stability = self._window_stability(walk_forward_windows)
        validation_status, validation_reason = self._validate_metrics(metrics, stability)

        return VectorBTBacktestResult(
            symbol=symbol,
            engine="vectorbt",
            total_return=metrics["total_return"],
            max_drawdown=metrics["max_drawdown"],
            sharpe_ratio=metrics["sharpe_ratio"],
            win_rate=metrics["win_rate"],
            profit_factor=metrics["profit_factor"],
            total_trades=metrics["total_trades"],
            exposure_time=metrics["exposure_time"],
            benchmark_return=metrics["benchmark_return"],
            excess_return=metrics["excess_return"],
            validation_status=validation_status,
            validation_reason=validation_reason,
            walk_forward_windows=walk_forward_windows,
            positive_window_ratio=stability["positive_window_ratio"],
            avg_window_return=stability["avg_window_return"],
            worst_window_return=stability["worst_window_return"],
            analytics=metrics["analytics"],
        )

    def build_raw_entries(self, close: pd.Series) -> pd.Series:
        latest = close.astype(float)
        ma5 = latest.rolling(5).mean()
        ma20 = latest.rolling(20).mean()
        ret3 = latest.pct_change(3)
        ret20 = latest.pct_change(20)
        high60 = latest.rolling(60).max()
        drawdown60 = latest / high60 - 1.0
        raw = (ret3 > 0.0) & (ret20 > -0.08) & (latest > ma5) & (latest > ma20) & (drawdown60 > -0.30)
        return raw.fillna(False).astype(bool)

    def build_entries(self, close: pd.Series) -> pd.Series:
        return self.build_raw_entries(close).shift(1, fill_value=False).astype(bool)

    def build_time_exits(self, entries: pd.Series) -> pd.Series:
        return entries.shift(self.config.max_hold_days, fill_value=False).astype(bool)

    def _run_portfolio(self, symbol: str, close: pd.Series, vbt: Any) -> dict[str, object]:
        entries = self.build_entries(close)
        exits = self.build_time_exits(entries)
        benchmark_return = self._benchmark_return(close)
        if int(entries.sum()) == 0:
            return {
                "symbol": symbol,
                "total_return": 0.0,
                "max_drawdown": 0.0,
                "sharpe_ratio": 0.0,
                "win_rate": 0.0,
                "profit_factor": 0.0,
                "total_trades": 0,
                "exposure_time": 0.0,
                "benchmark_return": benchmark_return,
                "excess_return": round(0.0 - benchmark_return, 4),
                "analytics": QuantStatsAnalyzer().summarize(pd.Series(dtype=float)),
            }

        portfolio = vbt.Portfolio.from_signals(
            close,
            entries,
            exits,
            init_cash=self.init_cash,
            size=self.position_fraction,
            size_type="percent",
            fees=self.fees,
            slippage=self.slippage,
            sl_stop=abs(self.config.hard_stop_pct),
            tp_stop=self.config.take_profit_trim_pct,
            freq="1D",
        )
        total_trades = int(portfolio.trades.count())
        if total_trades == 0:
            total_return = 0.0
            max_drawdown = 0.0
            sharpe_ratio = 0.0
            win_rate = 0.0
            profit_factor = 0.0
        else:
            total_return = round(self._safe_float(portfolio.total_return()), 4)
            max_drawdown = round(self._safe_float(portfolio.max_drawdown()), 4)
            sharpe_ratio = round(self._safe_float(portfolio.sharpe_ratio()), 4)
            win_rate = round(self._safe_float(portfolio.trades.win_rate()), 4)
            profit_factor = round(self._safe_float(portfolio.trades.profit_factor(), default=0.0, finite_cap=999.0), 4)
        analytics = QuantStatsAnalyzer().summarize(portfolio.returns())
        return {
            "symbol": symbol,
            "total_return": total_return,
            "max_drawdown": max_drawdown,
            "sharpe_ratio": sharpe_ratio,
            "win_rate": win_rate,
            "profit_factor": profit_factor,
            "total_trades": total_trades,
            "exposure_time": round(float(entries.sum()) / float(len(entries)), 4),
            "benchmark_return": benchmark_return,
            "excess_return": round(total_return - benchmark_return, 4),
            "analytics": analytics,
        }

    def _walk_forward_windows(self, symbol: str, close: pd.Series, vbt: Any) -> list[dict[str, object]]:
        if len(close) < 90:
            window_count = 2
        else:
            window_count = 3
        windows: list[dict[str, object]] = []
        for start, end in self._window_bounds(len(close), window_count):
            window = close.iloc[start:end]
            if len(window) < 30:
                continue
            metrics = self._run_portfolio(symbol, window, vbt)
            windows.append(
                {
                    "start": str(window.index[0].date()),
                    "end": str(window.index[-1].date()),
                    "total_return": metrics["total_return"],
                    "benchmark_return": metrics["benchmark_return"],
                    "excess_return": metrics["excess_return"],
                    "max_drawdown": metrics["max_drawdown"],
                    "total_trades": metrics["total_trades"],
                }
            )
        return windows

    def _window_bounds(self, length: int, window_count: int) -> list[tuple[int, int]]:
        base_size = length // window_count
        remainder = length % window_count
        bounds: list[tuple[int, int]] = []
        start = 0
        for idx in range(window_count):
            size = base_size + (1 if idx < remainder else 0)
            end = start + size
            bounds.append((start, end))
            start = end
        return bounds

    def _window_stability(self, windows: list[dict[str, object]]) -> dict[str, float]:
        returns = [float(window["total_return"]) for window in windows]
        if not returns:
            return {
                "positive_window_ratio": 0.0,
                "avg_window_return": 0.0,
                "worst_window_return": 0.0,
            }
        positive = sum(1 for value in returns if value > 0.0)
        return {
            "positive_window_ratio": round(positive / len(returns), 4),
            "avg_window_return": round(float(np.mean(returns)), 4),
            "worst_window_return": round(float(min(returns)), 4),
        }

    def _validate_metrics(self, metrics: dict[str, object], stability: dict[str, float]) -> tuple[str, str]:
        total_trades = int(metrics["total_trades"])
        total_return = float(metrics["total_return"])
        max_drawdown = float(metrics["max_drawdown"])
        win_rate = float(metrics["win_rate"])
        profit_factor = float(metrics["profit_factor"])
        excess_return = float(metrics["excess_return"])
        positive_window_ratio = float(stability["positive_window_ratio"])
        worst_window_return = float(stability["worst_window_return"])

        if total_trades == 0:
            return "fail", "No qualifying trades in the validation period."
        if total_return < 0.0 or profit_factor < 1.0:
            return "fail", "Backtest validation failed: negative edge or profit factor below 1."
        if max_drawdown <= -0.25:
            return "fail", "Backtest validation failed: max drawdown breached -25%."
        if total_trades < 3:
            return "watch", "Limited evidence: fewer than 3 historical trades."
        if win_rate < 0.40:
            return "watch", "Mixed evidence: win rate below 40%."
        if positive_window_ratio < 0.50:
            return "watch", "Unstable walk-forward evidence: fewer than half of windows are positive."
        if worst_window_return <= -0.15:
            return "watch", "Unstable walk-forward evidence: at least one validation window lost more than 15%."
        if excess_return < -0.10:
            return "watch", "Strategy lagged buy-and-hold by more than 10 percentage points."
        return "pass", "Backtest validation passed explicit edge, drawdown, and evidence gates."

    def _empty(self, symbol: str, close: pd.Series | None = None) -> VectorBTBacktestResult:
        benchmark_return = self._benchmark_return(close) if close is not None else 0.0
        return VectorBTBacktestResult(
            symbol=symbol,
            engine="vectorbt",
            total_return=0.0,
            max_drawdown=0.0,
            sharpe_ratio=0.0,
            win_rate=0.0,
            profit_factor=0.0,
            total_trades=0,
            exposure_time=0.0,
            benchmark_return=benchmark_return,
            excess_return=round(0.0 - benchmark_return, 4),
            validation_status="fail",
            validation_reason="No qualifying trades in the validation period.",
            walk_forward_windows=[],
            positive_window_ratio=0.0,
            avg_window_return=0.0,
            worst_window_return=0.0,
            analytics=QuantStatsAnalyzer().summarize(pd.Series(dtype=float)),
        )

    def _benchmark_return(self, close: pd.Series | None) -> float:
        if close is None or len(close) < 2:
            return 0.0
        return round(float(close.iloc[-1] / close.iloc[0] - 1.0), 4)

    def _safe_float(self, value: object, default: float = 0.0, finite_cap: float | None = None) -> float:
        try:
            number = float(value)
        except (TypeError, ValueError):
            return default
        if np.isnan(number):
            return default
        if np.isinf(number):
            return finite_cap if finite_cap is not None else default
        return number


class VectorBTStockBacktester:
    def __init__(
        self,
        init_cash: float = 10_000.0,
        position_fraction: float = 0.25,
        max_hold_days: int = 10,
        hard_stop_pct: float = -0.07,
        take_profit_pct: float = 0.12,
        fees: float = 0.0005,
        slippage: float = 0.0005,
    ):
        self.init_cash = init_cash
        self.position_fraction = position_fraction
        self.max_hold_days = max_hold_days
        self.hard_stop_pct = hard_stop_pct
        self.take_profit_pct = take_profit_pct
        self.fees = fees
        self.slippage = slippage

    def run_symbol(self, symbol: str, history: pd.DataFrame) -> VectorBTBacktestResult:
        try:
            import vectorbt as vbt
        except ImportError as exc:
            raise RuntimeError("Install the backtest extra to use VectorBT: pip install -e '.[backtest]'") from exc

        close = history["Close"].dropna().astype(float)
        if len(close) < 65:
            return self._empty(symbol)

        metrics = self._run_portfolio(symbol, close, vbt)
        if metrics["total_trades"] == 0:
            return self._empty(symbol, close)

        walk_forward_windows = self._walk_forward_windows(symbol, close, vbt)
        stability = self._window_stability(walk_forward_windows)
        validation_status, validation_reason = self._validate_metrics(metrics, stability)

        return VectorBTBacktestResult(
            symbol=symbol,
            engine="vectorbt",
            total_return=metrics["total_return"],
            max_drawdown=metrics["max_drawdown"],
            sharpe_ratio=metrics["sharpe_ratio"],
            win_rate=metrics["win_rate"],
            profit_factor=metrics["profit_factor"],
            total_trades=metrics["total_trades"],
            exposure_time=metrics["exposure_time"],
            benchmark_return=metrics["benchmark_return"],
            excess_return=metrics["excess_return"],
            validation_status=validation_status,
            validation_reason=validation_reason,
            walk_forward_windows=walk_forward_windows,
            positive_window_ratio=stability["positive_window_ratio"],
            avg_window_return=stability["avg_window_return"],
            worst_window_return=stability["worst_window_return"],
            analytics=metrics["analytics"],
        )

    def build_raw_entries(self, close: pd.Series) -> pd.Series:
        latest = close.astype(float)
        ma10 = latest.rolling(10).mean()
        ma20 = latest.rolling(20).mean()
        ma50 = latest.rolling(50).mean()
        ret5 = latest.pct_change(5)
        ret20 = latest.pct_change(20)
        ret60 = latest.pct_change(60)
        high20 = latest.rolling(20).max()
        not_extended = latest / high20 - 1.0 > -0.18
        raw = (ret20 > 0.02) & (ret60 > -0.05) & (ret5 > -0.03) & (latest > ma10) & (latest > ma20) & (ma20 >= ma50) & not_extended
        return raw.fillna(False).astype(bool)

    def build_entries(self, close: pd.Series) -> pd.Series:
        return self.build_raw_entries(close).shift(1, fill_value=False).astype(bool)

    def build_exits(self, close: pd.Series, entries: pd.Series) -> pd.Series:
        latest = close.astype(float)
        ma20 = latest.rolling(20).mean()
        raw_technical_exit = latest < ma20
        technical_exit = raw_technical_exit.shift(1, fill_value=False).astype(bool)
        time_exit = entries.shift(self.max_hold_days, fill_value=False).astype(bool)
        return (technical_exit | time_exit).reindex(close.index).fillna(False).astype(bool)

    def _run_portfolio(self, symbol: str, close: pd.Series, vbt: Any) -> dict[str, object]:
        entries = self.build_entries(close)
        exits = self.build_exits(close, entries)
        benchmark_return = self._benchmark_return(close)
        if int(entries.sum()) == 0:
            return {
                "symbol": symbol,
                "total_return": 0.0,
                "max_drawdown": 0.0,
                "sharpe_ratio": 0.0,
                "win_rate": 0.0,
                "profit_factor": 0.0,
                "total_trades": 0,
                "exposure_time": 0.0,
                "benchmark_return": benchmark_return,
                "excess_return": round(0.0 - benchmark_return, 4),
                "analytics": QuantStatsAnalyzer().summarize(pd.Series(dtype=float)),
            }

        portfolio = vbt.Portfolio.from_signals(
            close,
            entries,
            exits,
            init_cash=self.init_cash,
            size=self.position_fraction,
            size_type="percent",
            fees=self.fees,
            slippage=self.slippage,
            sl_stop=abs(self.hard_stop_pct),
            tp_stop=self.take_profit_pct,
            freq="1D",
        )
        total_trades = int(portfolio.trades.count())
        if total_trades == 0:
            total_return = 0.0
            max_drawdown = 0.0
            sharpe_ratio = 0.0
            win_rate = 0.0
            profit_factor = 0.0
        else:
            total_return = round(self._safe_float(portfolio.total_return()), 4)
            max_drawdown = round(self._safe_float(portfolio.max_drawdown()), 4)
            sharpe_ratio = round(self._safe_float(portfolio.sharpe_ratio()), 4)
            win_rate = round(self._safe_float(portfolio.trades.win_rate()), 4)
            profit_factor = round(self._safe_float(portfolio.trades.profit_factor(), default=0.0, finite_cap=999.0), 4)
        analytics = QuantStatsAnalyzer().summarize(portfolio.returns())
        return {
            "symbol": symbol,
            "total_return": total_return,
            "max_drawdown": max_drawdown,
            "sharpe_ratio": sharpe_ratio,
            "win_rate": win_rate,
            "profit_factor": profit_factor,
            "total_trades": total_trades,
            "exposure_time": round(float(entries.sum()) / float(len(entries)), 4),
            "benchmark_return": benchmark_return,
            "excess_return": round(total_return - benchmark_return, 4),
            "analytics": analytics,
        }

    def _walk_forward_windows(self, symbol: str, close: pd.Series, vbt: Any) -> list[dict[str, object]]:
        window_count = 3 if len(close) >= 90 else 2
        windows: list[dict[str, object]] = []
        for start, end in self._window_bounds(len(close), window_count):
            window = close.iloc[start:end]
            if len(window) < 30:
                continue
            metrics = self._run_portfolio(symbol, window, vbt)
            windows.append(
                {
                    "start": str(window.index[0].date()),
                    "end": str(window.index[-1].date()),
                    "total_return": metrics["total_return"],
                    "benchmark_return": metrics["benchmark_return"],
                    "excess_return": metrics["excess_return"],
                    "max_drawdown": metrics["max_drawdown"],
                    "total_trades": metrics["total_trades"],
                }
            )
        return windows

    def _window_bounds(self, length: int, window_count: int) -> list[tuple[int, int]]:
        base_size = length // window_count
        remainder = length % window_count
        bounds: list[tuple[int, int]] = []
        start = 0
        for idx in range(window_count):
            size = base_size + (1 if idx < remainder else 0)
            end = start + size
            bounds.append((start, end))
            start = end
        return bounds

    def _window_stability(self, windows: list[dict[str, object]]) -> dict[str, float]:
        returns = [float(window["total_return"]) for window in windows]
        if not returns:
            return {
                "positive_window_ratio": 0.0,
                "avg_window_return": 0.0,
                "worst_window_return": 0.0,
            }
        positive = sum(1 for value in returns if value > 0.0)
        return {
            "positive_window_ratio": round(positive / len(returns), 4),
            "avg_window_return": round(float(np.mean(returns)), 4),
            "worst_window_return": round(float(min(returns)), 4),
        }

    def _validate_metrics(self, metrics: dict[str, object], stability: dict[str, float]) -> tuple[str, str]:
        total_trades = int(metrics["total_trades"])
        total_return = float(metrics["total_return"])
        max_drawdown = float(metrics["max_drawdown"])
        win_rate = float(metrics["win_rate"])
        profit_factor = float(metrics["profit_factor"])
        excess_return = float(metrics["excess_return"])
        positive_window_ratio = float(stability["positive_window_ratio"])
        worst_window_return = float(stability["worst_window_return"])

        if total_trades == 0:
            return "fail", "No qualifying trades in the validation period."
        if total_return < 0.0 or profit_factor < 1.0:
            return "fail", "Backtest validation failed: negative edge or profit factor below 1."
        if max_drawdown <= -0.30:
            return "fail", "Backtest validation failed: max drawdown breached -30%."
        if total_trades < 3:
            return "watch", "Limited evidence: fewer than 3 historical trades."
        if win_rate < 0.42:
            return "watch", "Mixed evidence: win rate below 42%."
        if positive_window_ratio < 0.50:
            return "watch", "Unstable walk-forward evidence: fewer than half of windows are positive."
        if worst_window_return <= -0.15:
            return "watch", "Unstable walk-forward evidence: at least one validation window lost more than 15%."
        if excess_return < -0.15:
            return "watch", "Strategy lagged buy-and-hold by more than 15 percentage points."
        return "pass", "Backtest validation passed explicit edge, drawdown, and evidence gates."

    def _empty(self, symbol: str, close: pd.Series | None = None) -> VectorBTBacktestResult:
        benchmark_return = self._benchmark_return(close) if close is not None else 0.0
        return VectorBTBacktestResult(
            symbol=symbol,
            engine="vectorbt",
            total_return=0.0,
            max_drawdown=0.0,
            sharpe_ratio=0.0,
            win_rate=0.0,
            profit_factor=0.0,
            total_trades=0,
            exposure_time=0.0,
            benchmark_return=benchmark_return,
            excess_return=round(0.0 - benchmark_return, 4),
            validation_status="fail",
            validation_reason="No qualifying trades in the validation period.",
            walk_forward_windows=[],
            positive_window_ratio=0.0,
            avg_window_return=0.0,
            worst_window_return=0.0,
            analytics=QuantStatsAnalyzer().summarize(pd.Series(dtype=float)),
        )

    def _benchmark_return(self, close: pd.Series | None) -> float:
        if close is None or len(close) < 2:
            return 0.0
        return round(float(close.iloc[-1] / close.iloc[0] - 1.0), 4)

    def _safe_float(self, value: object, default: float = 0.0, finite_cap: float | None = None) -> float:
        try:
            number = float(value)
        except (TypeError, ValueError):
            return default
        if np.isnan(number):
            return default
        if np.isinf(number):
            return finite_cap if finite_cap is not None else default
        return number
