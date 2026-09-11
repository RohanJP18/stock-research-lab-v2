from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Any

import numpy as np
import pandas as pd

from stock_lab.performance_analytics import QuantStatsAnalyzer
from stock_lab.vectorbt_backtest import VectorBTLeveragedBacktester


@dataclass
class SweepResult:
    symbol: str
    variant_id: str
    params: dict[str, float | int]
    total_return: float
    max_drawdown: float
    sharpe_ratio: float
    win_rate: float
    profit_factor: float
    total_trades: int
    excess_return: float
    positive_window_ratio: float
    worst_window_return: float
    out_of_sample_folds: list[dict[str, object]]
    out_of_sample_positive_ratio: float
    out_of_sample_avg_return: float
    out_of_sample_worst_return: float
    robustness_score: float
    validation_status: str
    validation_reason: str
    rank_score: float

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


class LeveragedParameterSweeper:
    def __init__(
        self,
        hold_days: list[int] | None = None,
        hard_stops: list[float] | None = None,
        take_profits: list[float] | None = None,
        cv_splits: int = 3,
        cv_gap: int = 2,
    ):
        self.hold_days = hold_days or [2, 3, 4, 5]
        self.hard_stops = hard_stops or [-0.04, -0.05, -0.06]
        self.take_profits = take_profits or [0.08, 0.10, 0.12]
        self.cv_splits = cv_splits
        self.cv_gap = cv_gap

    def run_symbol(
        self,
        symbol: str,
        history: pd.DataFrame,
        config: Any,
        top_n: int = 5,
    ) -> list[SweepResult]:
        results = []
        for max_hold_days in self.hold_days:
            for hard_stop_pct in self.hard_stops:
                for take_profit_trim_pct in self.take_profits:
                    variant_config = replace(
                        config,
                        max_hold_days=max_hold_days,
                        hard_stop_pct=hard_stop_pct,
                        take_profit_trim_pct=take_profit_trim_pct,
                    )
                    backtest = VectorBTLeveragedBacktester(variant_config).run_symbol(symbol, history)
                    oos = self._out_of_sample_summary(symbol, history, variant_config)
                    params = {
                        "max_hold_days": max_hold_days,
                        "hard_stop_pct": hard_stop_pct,
                        "take_profit_trim_pct": take_profit_trim_pct,
                    }
                    results.append(
                        SweepResult(
                            symbol=symbol,
                            variant_id=self._variant_id(params),
                            params=params,
                            total_return=backtest.total_return,
                            max_drawdown=backtest.max_drawdown,
                            sharpe_ratio=backtest.sharpe_ratio,
                            win_rate=backtest.win_rate,
                            profit_factor=backtest.profit_factor,
                            total_trades=backtest.total_trades,
                            excess_return=backtest.excess_return,
                            positive_window_ratio=backtest.positive_window_ratio,
                            worst_window_return=backtest.worst_window_return,
                            out_of_sample_folds=oos["folds"],
                            out_of_sample_positive_ratio=oos["positive_ratio"],
                            out_of_sample_avg_return=oos["avg_return"],
                            out_of_sample_worst_return=oos["worst_return"],
                            robustness_score=oos["robustness_score"],
                            validation_status=backtest.validation_status,
                            validation_reason=backtest.validation_reason,
                            rank_score=self._rank_score(backtest, oos),
                        )
                    )
        return sorted(results, key=lambda result: result.rank_score, reverse=True)[:top_n]

    def summarize(self, symbol: str, history: pd.DataFrame, config: Any, top_n: int = 5) -> dict[str, object]:
        all_results = self.run_symbol(symbol, history, config, top_n=len(self.hold_days) * len(self.hard_stops) * len(self.take_profits))
        top_results = all_results[:top_n]
        counts = {
            "pass_count": sum(1 for result in all_results if result.validation_status == "pass"),
            "watch_count": sum(1 for result in all_results if result.validation_status == "watch"),
            "fail_count": sum(1 for result in all_results if result.validation_status == "fail"),
        }
        return {
            "symbol": symbol,
            "variants_tested": len(all_results),
            **counts,
            "best_variant": top_results[0].to_dict() if top_results else {},
            "top_variants": [result.to_dict() for result in top_results],
        }

    def _out_of_sample_summary(self, symbol: str, history: pd.DataFrame, config: Any) -> dict[str, object]:
        close = history["Close"].dropna().astype(float)
        if len(close) < 90 or self.cv_splits < 2:
            return {
                "folds": [],
                "positive_ratio": 0.0,
                "avg_return": 0.0,
                "worst_return": 0.0,
                "robustness_score": 0.0,
            }

        folds = []
        for fold_number, (train_idx, test_idx) in enumerate(self._time_series_splits(len(close)), start=1):
            if len(train_idx) == 0 or len(test_idx) == 0:
                continue
            result = self._evaluate_fold(symbol, close, train_idx, test_idx, config)
            folds.append(
                {
                    "fold": fold_number,
                    "train_start": str(close.index[int(train_idx[0])].date()),
                    "train_end": str(close.index[int(train_idx[-1])].date()),
                    "test_start": str(close.index[int(test_idx[0])].date()),
                    "test_end": str(close.index[int(test_idx[-1])].date()),
                    **result,
                }
            )

        returns = [float(fold["total_return"]) for fold in folds]
        if not returns:
            return {
                "folds": [],
                "positive_ratio": 0.0,
                "avg_return": 0.0,
                "worst_return": 0.0,
                "robustness_score": 0.0,
            }
        positive_ratio = float(sum(value > 0.0 for value in returns) / len(returns))
        avg_return = float(np.mean(returns))
        worst_return = float(min(returns))
        fold_dispersion = float(np.std(returns))
        avg_drawdown = float(np.mean([float(fold["max_drawdown"]) for fold in folds]))
        avg_trades = float(np.mean([float(fold["total_trades"]) for fold in folds]))
        robustness_score = round(
            100.0 * avg_return
            + 45.0 * positive_ratio
            + 80.0 * worst_return
            + 45.0 * avg_drawdown
            + 2.0 * min(avg_trades, 15.0)
            - 25.0 * fold_dispersion,
            4,
        )
        return {
            "folds": folds,
            "positive_ratio": round(positive_ratio, 4),
            "avg_return": round(avg_return, 4),
            "worst_return": round(worst_return, 4),
            "robustness_score": robustness_score,
        }

    def _time_series_splits(self, length: int) -> list[tuple[np.ndarray, np.ndarray]]:
        try:
            from sklearn.model_selection import TimeSeriesSplit
        except ImportError:
            return self._fallback_time_series_splits(length)

        try:
            splitter = TimeSeriesSplit(n_splits=self.cv_splits, gap=self.cv_gap)
            return [(train, test) for train, test in splitter.split(np.arange(length))]
        except ValueError:
            return self._fallback_time_series_splits(length)

    def _fallback_time_series_splits(self, length: int) -> list[tuple[np.ndarray, np.ndarray]]:
        splits = []
        fold_size = length // (self.cv_splits + 1)
        if fold_size <= self.cv_gap + 1:
            return splits
        for fold in range(1, self.cv_splits + 1):
            test_start = fold * fold_size
            test_end = min(length, test_start + fold_size)
            train_end = max(0, test_start - self.cv_gap)
            if train_end == 0 or test_start >= test_end:
                continue
            splits.append((np.arange(0, train_end), np.arange(test_start, test_end)))
        return splits

    def _evaluate_fold(
        self,
        symbol: str,
        close: pd.Series,
        train_idx: np.ndarray,
        test_idx: np.ndarray,
        config: Any,
    ) -> dict[str, object]:
        try:
            import vectorbt as vbt
        except ImportError as exc:
            raise RuntimeError("Install the backtest extra to use VectorBT: pip install -e '.[backtest]'") from exc

        backtester = VectorBTLeveragedBacktester(config)
        test_start_pos = int(test_idx[0])
        test_end_pos = min(len(close) - 1, int(test_idx[-1]) + int(config.max_hold_days))
        evaluation_index = close.index[test_start_pos : test_end_pos + 1]
        entries = backtester.build_entries(close)
        entries = entries.where((close.index >= evaluation_index[0]) & (close.index <= close.index[int(test_idx[-1])]), False)
        exits = backtester.build_time_exits(entries)
        portfolio = vbt.Portfolio.from_signals(
            close,
            entries,
            exits,
            init_cash=10_000.0,
            size=0.35,
            size_type="percent",
            fees=0.0005,
            slippage=0.001,
            sl_stop=abs(config.hard_stop_pct),
            tp_stop=config.take_profit_trim_pct,
            freq="1D",
        )
        fold_returns = portfolio.returns().reindex(evaluation_index).fillna(0.0)
        analytics = QuantStatsAnalyzer().summarize(fold_returns)
        return {
            "total_return": round(float(analytics["total_return"]), 4),
            "max_drawdown": round(float(analytics["max_drawdown"]), 4),
            "sharpe_ratio": round(float(analytics["sharpe_ratio"]), 4),
            "total_trades": int(portfolio.trades.count()),
        }

    def _rank_score(self, result: Any, oos: dict[str, object] | None = None) -> float:
        oos = oos or {}
        status_bonus = {"pass": 100.0, "watch": 35.0, "fail": -100.0}.get(result.validation_status, -25.0)
        return round(
            status_bonus
            + 100.0 * float(result.total_return)
            + 40.0 * float(result.excess_return)
            + 25.0 * float(result.positive_window_ratio)
            + 1.5 * float(oos.get("robustness_score", 0.0))
            + 20.0 * min(float(result.profit_factor), 5.0)
            + 5.0 * min(float(result.total_trades), 20.0)
            + 60.0 * float(result.max_drawdown),
            4,
        )

    def _variant_id(self, params: dict[str, float | int]) -> str:
        return (
            f"hold{params['max_hold_days']}"
            f"_stop{abs(float(params['hard_stop_pct'])):.0%}"
            f"_tp{float(params['take_profit_trim_pct']):.0%}"
        )
