from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable

import pandas as pd

from stock_lab.data import PriceHistory


@dataclass
class MissedMove:
    symbol: str
    return_5d: float
    return_10d: float
    latest_close: float
    miss_reasons: list[str]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def audit_missed_moves(
    histories: PriceHistory,
    *,
    previous_universe: Iterable[str] = (),
    min_return_5d: float = 0.20,
    min_return_10d: float = 0.30,
    as_of: pd.Timestamp | str | None = None,
) -> list[MissedMove]:
    previous = {str(symbol).strip().upper() for symbol in previous_universe if str(symbol).strip()}
    moves: list[MissedMove] = []
    for raw_symbol, frame in histories.items():
        symbol = str(raw_symbol).strip().upper()
        frame = _slice_as_of(frame, as_of)
        if not isinstance(frame, pd.DataFrame) or "Close" not in frame or len(frame) < 11:
            continue
        close = frame["Close"].astype(float).dropna()
        if len(close) < 11 or float(close.iloc[-1]) <= 0:
            continue
        return_5d = _window_return(close, 5)
        return_10d = _window_return(close, 10)
        if return_5d < min_return_5d and return_10d < min_return_10d:
            continue
        reasons = []
        if symbol not in previous:
            reasons.append("not_in_previous_universe")
        if return_5d >= min_return_5d:
            reasons.append("5d_move_threshold_crossed")
        if return_10d >= min_return_10d:
            reasons.append("10d_move_threshold_crossed")
        moves.append(
            MissedMove(
                symbol=symbol,
                return_5d=round(return_5d, 4),
                return_10d=round(return_10d, 4),
                latest_close=round(float(close.iloc[-1]), 4),
                miss_reasons=reasons or ["move_detected_inside_previous_universe"],
            )
        )
    return sorted(moves, key=lambda item: (-item.return_5d, -item.return_10d, item.symbol))


def _window_return(close: pd.Series, window: int) -> float:
    if len(close) <= window:
        window = max(len(close) - 1, 1)
    return float(close.iloc[-1] / close.iloc[-window - 1] - 1.0)


def _slice_as_of(frame: pd.DataFrame, as_of: pd.Timestamp | str | None) -> pd.DataFrame:
    if as_of is None or not isinstance(frame, pd.DataFrame) or frame.empty:
        return frame
    cutoff = pd.Timestamp(as_of)
    index = pd.to_datetime(frame.index)
    return frame.loc[index <= cutoff].copy()
