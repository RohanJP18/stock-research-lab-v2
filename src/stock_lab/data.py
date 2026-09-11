from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, Mapping, Optional

import numpy as np
import pandas as pd

from stock_lab.trading_calendar import TradingCalendar


PriceHistory = Dict[str, pd.DataFrame]


class DataProvider:
    def get_price_history(self, symbols: Iterable[str], lookback_days: int) -> PriceHistory:
        raise NotImplementedError


@dataclass
class CachedDataProvider(DataProvider):
    """Reuse one market snapshot across discovery and downstream scoring."""

    provider: DataProvider
    cache: PriceHistory = field(default_factory=dict)
    cached_lookback_days: int = 0

    def get_price_history(self, symbols: Iterable[str], lookback_days: int) -> PriceHistory:
        requested = list(dict.fromkeys(str(symbol).strip().upper() for symbol in symbols if str(symbol).strip()))
        if lookback_days > self.cached_lookback_days:
            fetched = self.provider.get_price_history(requested, lookback_days)
            self.cache.update(fetched)
            self.cached_lookback_days = lookback_days
        else:
            missing = [symbol for symbol in requested if symbol not in self.cache]
            if missing:
                self.cache.update(self.provider.get_price_history(missing, lookback_days))
        return {symbol: self.cache[symbol] for symbol in requested if symbol in self.cache}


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
    batch_size: int = 200
    request_timeout_seconds: int = 20
    batch_retries: int = 2
    threads: bool | int = False
    last_failures: dict[str, str] = field(default_factory=dict)

    def get_price_history(self, symbols: Iterable[str], lookback_days: int) -> PriceHistory:
        try:
            import yfinance as yf
        except ImportError as exc:
            raise RuntimeError("Install the live extra to use yfinance: pip install '.[live]'") from exc

        requested = list(dict.fromkeys(str(symbol).strip().upper() for symbol in symbols if str(symbol).strip()))
        period = f"{max(lookback_days, 30)}d"
        histories: PriceHistory = {}
        self.last_failures = {}
        batch_size = max(1, int(self.batch_size))
        for start in range(0, len(requested), batch_size):
            batch = requested[start : start + batch_size]
            try:
                frame = self._download_batch(yf, batch, period)
                for symbol in batch:
                    self._add_history(histories, frame, symbol)
            except Exception as exc:
                for symbol in batch:
                    self.last_failures[symbol] = f"batch_download_failed:{exc}"
        for symbol in requested:
            if symbol not in histories and symbol not in self.last_failures:
                self.last_failures[symbol] = "no_usable_history"
        return histories

    def _download_batch(self, yf, symbols: list[str], period: str) -> pd.DataFrame:
        last_error: Exception | None = None
        tickers = symbols if len(symbols) > 1 else symbols[0]
        for _ in range(max(1, int(self.batch_retries))):
            try:
                frame = yf.download(
                    tickers,
                    period=period,
                    interval="1d",
                    auto_adjust=self.auto_adjust,
                    progress=False,
                    threads=self.threads,
                    group_by="column",
                    timeout=self.request_timeout_seconds,
                )
                if not frame.empty:
                    return frame
                last_error = ValueError("empty_download")
            except Exception as exc:
                last_error = exc
        raise RuntimeError(str(last_error or "batch_download_failed"))

    def _add_history(self, histories: PriceHistory, frame: pd.DataFrame, symbol: str) -> None:
        try:
            close = self._series(frame, "Close", symbol)
            volume = self._series(frame, "Volume", symbol) if self._has_column(frame, "Volume") else pd.Series(0, index=frame.index)
            normalized = pd.DataFrame({"Close": close, "Volume": volume}).dropna()
            normalized = self._drop_incomplete_session(normalized)
            if normalized.empty:
                raise ValueError("no_usable_history")
            histories[symbol] = normalized
        except Exception as exc:
            self.last_failures[symbol] = str(exc)

    def _drop_incomplete_session(self, frame: pd.DataFrame) -> pd.DataFrame:
        state = TradingCalendar().session_state()
        if state["is_trading_session"] and state["last_completed_session"] != state["last_session"]:
            current_date = pd.Timestamp(state["as_of_date"]).date()
            dates = pd.to_datetime(frame.index).date
            return frame.loc[dates < current_date].copy()
        return frame

    def _has_column(self, frame: pd.DataFrame, name: str) -> bool:
        if isinstance(frame.columns, pd.MultiIndex):
            return name in frame.columns.get_level_values(0)
        return name in frame.columns

    def _series(self, frame: pd.DataFrame, name: str, symbol: str) -> pd.Series:
        if isinstance(frame.columns, pd.MultiIndex):
            if (name, symbol) in frame.columns:
                value = frame[(name, symbol)]
            elif name in frame.columns.get_level_values(0) and len(frame[name].columns) == 1:
                value = frame[name].iloc[:, 0]
            else:
                raise KeyError(f"{symbol} has no {name} column in the batch download")
        else:
            value = frame[name]
        if isinstance(value, pd.DataFrame):
            value = value.iloc[:, 0]
        return value.astype(float)


def validate_price_history(
    histories: PriceHistory,
    min_rows: int = 40,
    max_staleness_days: int | None = None,
    as_of: pd.Timestamp | None = None,
    min_latest_date: pd.Timestamp | str | None = None,
) -> None:
    reference_time = (as_of or pd.Timestamp.today()).normalize()
    required_latest = pd.Timestamp(min_latest_date).normalize() if min_latest_date is not None else None
    for symbol, frame in histories.items():
        required = {"Close", "Volume"}
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"{symbol} missing required columns: {sorted(missing)}")
        if frame.index.has_duplicates:
            raise ValueError(f"{symbol} has duplicate timestamps")
        if not frame.index.is_monotonic_increasing:
            raise ValueError(f"{symbol} timestamps must be sorted ascending")
        if frame[list(required)].isna().any().any():
            raise ValueError(f"{symbol} has missing price history values")
        if len(frame.dropna()) < min_rows:
            raise ValueError(f"{symbol} has too little data: {len(frame)} rows")
        if (frame["Close"] <= 0).any():
            raise ValueError(f"{symbol} has non-positive close prices")
        if max_staleness_days is not None:
            latest = pd.Timestamp(frame.index[-1]).normalize()
            age_days = int((reference_time - latest).days)
            if age_days > max_staleness_days:
                raise ValueError(f"{symbol} price history is stale by {age_days} days")
        if required_latest is not None:
            latest = pd.Timestamp(frame.index[-1]).normalize()
            if latest < required_latest:
                raise ValueError(
                    f"{symbol} price history ends at {latest.date()}, before latest required trading session "
                    f"{required_latest.date()}"
                )
