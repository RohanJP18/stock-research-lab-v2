from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import warnings

import numpy as np
import pandas as pd


@dataclass
class QuantStatsAnalyzer:
    periods_per_year: int = 252

    def summarize(self, returns: pd.Series) -> dict[str, object]:
        try:
            import quantstats as qs
        except ImportError as exc:
            raise RuntimeError("Install the analytics extra to use QuantStats: pip install -e '.[analytics]'") from exc

        clean = self._clean_returns(returns)
        if clean.empty:
            return self._empty()

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return {
                "engine": "quantstats",
                "observations": int(len(clean)),
                "total_return": self._safe(qs.stats.comp(clean)),
                "annualized_return": self._safe(qs.stats.cagr(clean, periods=self.periods_per_year)),
                "annualized_volatility": self._safe(qs.stats.volatility(clean, periods=self.periods_per_year)),
                "sharpe_ratio": self._safe(qs.stats.sharpe(clean, periods=self.periods_per_year)),
                "sortino_ratio": self._safe(qs.stats.sortino(clean, periods=self.periods_per_year)),
                "calmar_ratio": self._safe(qs.stats.calmar(clean)),
                "max_drawdown": self._safe(qs.stats.max_drawdown(clean)),
                "value_at_risk_95": self._safe(qs.stats.var(clean)),
                "conditional_value_at_risk_95": self._safe(qs.stats.cvar(clean)),
                "gain_to_pain_ratio": self._safe(qs.stats.gain_to_pain_ratio(clean)),
                "ulcer_index": self._safe(qs.stats.ulcer_index(clean)),
            }

    def _clean_returns(self, returns: pd.Series) -> pd.Series:
        clean = pd.Series(returns).astype(float).replace([np.inf, -np.inf], np.nan).dropna()
        if not isinstance(clean.index, pd.DatetimeIndex):
            clean.index = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=len(clean))
        return clean

    def _empty(self) -> dict[str, object]:
        return {
            "engine": "quantstats",
            "observations": 0,
            "total_return": 0.0,
            "annualized_return": 0.0,
            "annualized_volatility": 0.0,
            "sharpe_ratio": 0.0,
            "sortino_ratio": 0.0,
            "calmar_ratio": 0.0,
            "max_drawdown": 0.0,
            "value_at_risk_95": 0.0,
            "conditional_value_at_risk_95": 0.0,
            "gain_to_pain_ratio": 0.0,
            "ulcer_index": 0.0,
        }

    def _safe(self, value: Any, default: float = 0.0) -> float:
        try:
            number = float(value)
        except (TypeError, ValueError):
            return default
        if np.isnan(number) or np.isinf(number):
            return default
        return round(number, 6)
