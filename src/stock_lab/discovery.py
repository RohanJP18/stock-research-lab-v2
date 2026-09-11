from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Iterable, Mapping

import numpy as np
import pandas as pd

from stock_lab.data import PriceHistory


DEFAULT_DISCOVERY_SYMBOLS = [
    "NVDA", "MSFT", "AAPL", "META", "GOOGL", "AMZN", "AMD", "AVGO", "ANET", "QQQ", "SPY",
    "PLTR", "CRWD", "PANW", "DDOG", "SNOW", "MDB", "NET", "SHOP", "UBER", "HOOD", "COIN",
    "TSLA", "SMCI", "MU", "MRVL", "LITE", "COHR", "TER", "ISRG", "RXRX", "TWST", "ILMN",
    "SDGR", "IONQ", "RGTI", "OKLO", "LEU", "CEG", "BE", "RKLB", "ASTS", "ORCL", "NFLX",
]


@dataclass(frozen=True)
class DiscoveryConfig:
    """Controls the broad scan that feeds the existing research engine."""

    top_n: int = 30
    min_discovery_score: float = 55.0
    min_history_rows: int = 40
    min_price: float = 3.0
    min_average_volume: float = 250_000.0
    drawdown_window: int = 60
    relative_strength_window: int = 20


@dataclass
class DiscoveryCandidate:
    symbol: str
    discovery_score: float
    categories: list[str]
    thesis: str
    drawdown_from_high: float
    return_5d: float
    return_20d: float
    relative_return_20d: float
    average_volume: float
    latest_volume_ratio: float
    discount_score: float
    recovery_score: float
    relative_strength_score: float
    volume_score: float
    breakout_score: float
    risk_score: float
    selected: bool = False
    rejection_reason: str = ""

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass
class DiscoveryReport:
    selected_symbols: list[str]
    candidates: list[DiscoveryCandidate]
    excluded_symbols: dict[str, str]
    missed_moves: list[dict[str, object]] = field(default_factory=list)
    benchmark_symbol: str = "QQQ"
    as_of: str = ""
    source_symbols: list[str] = field(default_factory=list)

    @property
    def by_symbol(self) -> dict[str, DiscoveryCandidate]:
        return {candidate.symbol: candidate for candidate in self.candidates}

    def to_dict(self) -> dict[str, object]:
        return {
            "selected_symbols": self.selected_symbols,
            "candidates": [candidate.to_dict() for candidate in self.candidates],
            "excluded_symbols": self.excluded_symbols,
            "missed_moves": self.missed_moves,
            "benchmark_symbol": self.benchmark_symbol,
            "as_of": self.as_of,
            "source_symbols": self.source_symbols,
        }


class MarketDiscoveryFunnel:
    """Rank broad candidate histories before the normal scoring/backtest pipeline."""

    def __init__(self, config: DiscoveryConfig | None = None, benchmark_symbol: str = "QQQ"):
        self.config = config or DiscoveryConfig()
        self.benchmark_symbol = benchmark_symbol.upper()

    def discover(
        self,
        histories: PriceHistory,
        *,
        anchor_symbols: Iterable[str] = (),
        current_holdings: Iterable[str] = (),
        previous_universe: Iterable[str] = (),
        as_of: pd.Timestamp | str | None = None,
        required_latest: pd.Timestamp | str | None = None,
    ) -> DiscoveryReport:
        anchors = {str(symbol).strip().upper() for symbol in anchor_symbols if str(symbol).strip()}
        holdings = {str(symbol).strip().upper() for symbol in current_holdings if str(symbol).strip()}
        anchors.update(holdings)
        benchmark = histories.get(self.benchmark_symbol)
        benchmark_return = self._window_return(benchmark["Close"], self.config.relative_strength_window) if benchmark is not None else 0.0

        candidates: list[DiscoveryCandidate] = []
        excluded: dict[str, str] = {}
        latest_dates: list[pd.Timestamp] = []
        for raw_symbol, frame in histories.items():
            symbol = str(raw_symbol).strip().upper()
            frame = self._slice_as_of(frame, as_of)
            valid, reason = self._validate_candidate(frame)
            if not valid:
                excluded[symbol] = reason
                continue
            if required_latest is not None:
                required_date = pd.Timestamp(required_latest).normalize()
                latest_date = pd.Timestamp(frame.index[-1]).normalize()
                if latest_date < required_date:
                    excluded[symbol] = "stale_history_before_required_session"
                    continue
            close = frame["Close"].astype(float).dropna()
            volume = frame["Volume"].astype(float).dropna()
            latest_dates.append(pd.Timestamp(frame.index[-1]).normalize())
            candidate = self._score_candidate(
                symbol,
                close,
                volume,
                benchmark_return,
                is_holding=symbol in holdings,
                is_anchor=symbol in anchors,
            )
            candidates.append(candidate)

        candidates.sort(key=lambda item: (-item.discovery_score, item.symbol))
        selected: list[str] = []
        for candidate in candidates:
            if candidate.symbol in anchors or candidate.discovery_score >= self.config.min_discovery_score:
                selected.append(candidate.symbol)
        selected = self._limit_selection(selected, candidates, anchors)
        selected_set = set(selected)
        for candidate in candidates:
            candidate.selected = candidate.symbol in selected_set
            if not candidate.selected and not candidate.rejection_reason:
                candidate.rejection_reason = "below_discovery_threshold_or_selection_limit"

        for candidate in candidates:
            if not candidate.selected:
                excluded.setdefault(candidate.symbol, candidate.rejection_reason)

        as_of = max(latest_dates).date().isoformat() if latest_dates else ""
        sliced_histories = {
            str(symbol).strip().upper(): self._slice_as_of(frame, as_of)
            for symbol, frame in histories.items()
        }
        missed = [item.to_dict() for item in self._missed_moves(sliced_histories, previous_universe)]
        return DiscoveryReport(
            selected_symbols=selected,
            candidates=candidates,
            excluded_symbols=excluded,
            missed_moves=missed,
            benchmark_symbol=self.benchmark_symbol,
            as_of=as_of,
            source_symbols=sorted(str(symbol).upper() for symbol in histories),
        )

    def _validate_candidate(self, frame: pd.DataFrame) -> tuple[bool, str]:
        if not isinstance(frame, pd.DataFrame):
            return False, "history_is_not_a_dataframe"
        required = {"Close", "Volume"}
        if not required.issubset(frame.columns):
            return False, "missing_close_or_volume"
        if len(frame) < self.config.min_history_rows:
            return False, f"insufficient_history_rows:{len(frame)}"
        if frame.index.has_duplicates or not frame.index.is_monotonic_increasing:
            return False, "history_timestamps_invalid"
        close = frame["Close"].astype(float)
        volume = frame["Volume"].astype(float)
        if close.isna().any() or volume.isna().any():
            return False, "history_contains_missing_values"
        if (close <= 0).any():
            return False, "non_positive_price"
        if float(close.iloc[-1]) < self.config.min_price:
            return False, "latest_price_below_minimum"
        if float(volume.tail(20).mean()) < self.config.min_average_volume:
            return False, "average_volume_below_minimum"
        return True, ""

    def _score_candidate(
        self,
        symbol: str,
        close: pd.Series,
        volume: pd.Series,
        benchmark_return: float,
        *,
        is_holding: bool,
        is_anchor: bool,
    ) -> DiscoveryCandidate:
        latest = float(close.iloc[-1])
        high = float(close.tail(min(self.config.drawdown_window, len(close))).max())
        drawdown = latest / high - 1.0 if high else 0.0
        return_5d = self._window_return(close, 5)
        return_20d = self._window_return(close, self.config.relative_strength_window)
        relative_return = return_20d - benchmark_return
        sma10 = float(close.tail(min(10, len(close))).mean())
        sma20 = float(close.tail(min(20, len(close))).mean())
        prior_high = float(close.iloc[:-1].tail(min(20, max(len(close) - 1, 1))).max())
        latest_volume_ratio = float(volume.iloc[-1] / max(volume.tail(20).mean(), 1.0))

        discount_score = self._clamp((-drawdown - 0.05) / 0.25 * 100.0)
        recovery_score = self._clamp(
            50.0
            + 300.0 * return_5d
            + (20.0 if latest > sma10 else 0.0)
            + (20.0 if latest > sma20 else 0.0)
        )
        relative_score = self._clamp(50.0 + 300.0 * relative_return)
        volume_score = self._clamp(50.0 + 35.0 * (latest_volume_ratio - 1.0))
        breakout_score = 100.0 if latest > prior_high else self._clamp(50.0 + 1_000.0 * (latest / max(prior_high, 1.0) - 0.95))
        volatility = float(close.pct_change().dropna().tail(60).std() * np.sqrt(252))
        risk_score = self._clamp(88.0 - 100.0 * volatility)

        score = (
            0.25 * discount_score
            + 0.25 * recovery_score
            + 0.15 * relative_score
            + 0.15 * volume_score
            + 0.10 * breakout_score
            + 0.10 * risk_score
        )
        categories: list[str] = []
        if drawdown <= -0.10 and return_5d >= 0.05 and latest > sma10:
            categories.append("discount_recovery")
        if breakout_score >= 75.0 and relative_score >= 55.0 and return_20d > 0.0:
            categories.append("breakout")
        if is_holding:
            categories.append("current_holding")
        elif is_anchor:
            categories.append("universe_anchor")
        if not categories:
            categories.append("watch")

        thesis = self._thesis(categories, drawdown, return_5d, return_20d, latest_volume_ratio)
        return DiscoveryCandidate(
            symbol=symbol,
            discovery_score=round(score, 2),
            categories=categories,
            thesis=thesis,
            drawdown_from_high=round(drawdown, 4),
            return_5d=round(return_5d, 4),
            return_20d=round(return_20d, 4),
            relative_return_20d=round(relative_return, 4),
            average_volume=round(float(volume.tail(20).mean()), 2),
            latest_volume_ratio=round(latest_volume_ratio, 2),
            discount_score=round(discount_score, 2),
            recovery_score=round(recovery_score, 2),
            relative_strength_score=round(relative_score, 2),
            volume_score=round(volume_score, 2),
            breakout_score=round(breakout_score, 2),
            risk_score=round(risk_score, 2),
        )

    def _limit_selection(
        self,
        selected: list[str],
        candidates: list[DiscoveryCandidate],
        anchors: set[str],
    ) -> list[str]:
        ranked = {candidate.symbol: candidate for candidate in candidates}
        anchor_selection = [symbol for symbol in selected if symbol in anchors]
        ranked_selection = [candidate.symbol for candidate in candidates if candidate.symbol in selected and candidate.symbol not in anchors]
        return anchor_selection + ranked_selection[: max(0, self.config.top_n - len(anchor_selection))]

    def _missed_moves(self, histories: PriceHistory, previous_universe: Iterable[str]):
        from stock_lab.missed_move_audit import audit_missed_moves

        return audit_missed_moves(histories, previous_universe=previous_universe)

    @staticmethod
    def _slice_as_of(frame: pd.DataFrame, as_of: pd.Timestamp | str | None) -> pd.DataFrame:
        if as_of is None or not isinstance(frame, pd.DataFrame) or frame.empty:
            return frame
        cutoff = pd.Timestamp(as_of)
        index = pd.to_datetime(frame.index)
        return frame.loc[index <= cutoff].copy()

    def _thesis(self, categories: list[str], drawdown: float, return_5d: float, return_20d: float, volume_ratio: float) -> str:
        if "discount_recovery" in categories:
            return f"Recovery candidate: {drawdown:.1%} below its recent high, then {return_5d:.1%} over 5d with {volume_ratio:.1f}x volume confirmation."
        if "breakout" in categories:
            return f"Breakout candidate: {return_20d:.1%} over 20d, above its prior 20d high, with {volume_ratio:.1f}x volume confirmation."
        if "current_holding" in categories:
            return "Existing holding retained for position review even if it does not rank in the discovery shortlist."
        return "Watch candidate retained for comparison; it has not earned a discovery category yet."

    @staticmethod
    def _window_return(close: pd.Series, window: int) -> float:
        if len(close) <= window:
            window = max(len(close) - 1, 1)
        return float(close.iloc[-1] / close.iloc[-window - 1] - 1.0)

    @staticmethod
    def _clamp(value: float, low: float = 0.0, high: float = 100.0) -> float:
        return max(low, min(high, float(value)))
