from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, Mapping, Optional

import numpy as np
import pandas as pd


PriceHistory = Dict[str, pd.DataFrame]


class DataProvider:
    def get_price_history(self, symbols: Iterable[str], lookback_days: int) -> PriceHistory:
        raise NotImplementedError


@dataclass
class SyntheticDataProvider(DataProvider):
    symbols: Iterable[str]
    trend_overrides: Mapping[str, float] = field(default_factory=dict)
    seed: int = 42

    def get_price_history(self, symbols: Iterable[str], lookback_days: int) -> PriceHistory:
        rng = np.random.default_rng(self.seed)
        dates = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=lookback_days)
        histories: PriceHistory = {}

        for index, symbol in enumerate(symbols):
            base_trend = self.trend_overrides.get(symbol, self._default_trend(symbol))
            noise = rng.normal(loc=0.0, scale=0.012 + index * 0.0007, size=len(dates))
            returns = base_trend / 21.0 + noise
            prices = 100.0 * np.cumprod(1.0 + returns)
            volume = rng.integers(1_000_000, 12_000_000, size=len(dates))
            histories[symbol] = pd.DataFrame(
                {
                    "Close": prices,
                    "Volume": volume,
                },
                index=dates,
            )

        return histories

    def _default_trend(self, symbol: str) -> float:
        bucket = sum(ord(ch) for ch in symbol) % 7
        return (bucket - 3) / 350.0


@dataclass
class YFinanceDataProvider(DataProvider):
    auto_adjust: bool = True

    def get_price_history(self, symbols: Iterable[str], lookback_days: int) -> PriceHistory:
        try:
            import yfinance as yf
        except ImportError as exc:
            raise RuntimeError("Install the live extra to use yfinance: pip install '.[live]'") from exc

        period = f"{max(lookback_days, 30)}d"
        histories: PriceHistory = {}
        for symbol in symbols:
            frame = yf.download(
                symbol,
                period=period,
                interval="1d",
                auto_adjust=self.auto_adjust,
                progress=False,
                threads=False,
            )
            if frame.empty:
                continue
            close = self._series(frame, "Close", symbol)
            volume = self._series(frame, "Volume", symbol) if self._has_column(frame, "Volume") else pd.Series(0, index=frame.index)
            histories[symbol] = pd.DataFrame({"Close": close, "Volume": volume}).dropna()
        return histories

    def _has_column(self, frame: pd.DataFrame, name: str) -> bool:
        if isinstance(frame.columns, pd.MultiIndex):
            return name in frame.columns.get_level_values(0)
        return name in frame.columns

    def _series(self, frame: pd.DataFrame, name: str, symbol: str) -> pd.Series:
        if isinstance(frame.columns, pd.MultiIndex):
            value = frame[(name, symbol)] if (name, symbol) in frame.columns else frame[name].iloc[:, 0]
        else:
            value = frame[name]
        if isinstance(value, pd.DataFrame):
            value = value.iloc[:, 0]
        return value.astype(float)


def validate_price_history(histories: PriceHistory, min_rows: int = 40) -> None:
    for symbol, frame in histories.items():
        required = {"Close", "Volume"}
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"{symbol} missing required columns: {sorted(missing)}")
        if len(frame.dropna()) < min_rows:
            raise ValueError(f"{symbol} has too little data: {len(frame)} rows")
        if (frame["Close"] <= 0).any():
            raise ValueError(f"{symbol} has non-positive close prices")
