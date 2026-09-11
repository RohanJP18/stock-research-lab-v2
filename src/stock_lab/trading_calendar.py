from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import pandas as pd


class TradingCalendar:
    def __init__(self, market: str = "NYSE"):
        self.market = market

    def session_state(self, as_of: pd.Timestamp | datetime | None = None) -> dict[str, Any]:
        timestamp = pd.Timestamp(as_of if as_of is not None else datetime.now(timezone.utc))
        if timestamp.tzinfo is None:
            timestamp = timestamp.tz_localize("UTC")
        timestamp = timestamp.tz_convert("America/New_York")
        as_of_date = timestamp.normalize().date()

        try:
            sessions = self._package_sessions(as_of_date)
            source = "pandas_market_calendars"
        except Exception:
            sessions = self._fallback_sessions(as_of_date)
            source = "pandas_bdate_fallback"

        session_dates = [session.date() for session in sessions]
        is_session = as_of_date in session_dates
        last_session = session_dates[-1] if session_dates else None
        last_completed_session = last_session
        if is_session and timestamp.hour < 16:
            prior_sessions = [date for date in session_dates if date < as_of_date]
            last_completed_session = prior_sessions[-1] if prior_sessions else None
        return {
            "market": self.market,
            "calendar_source": source,
            "as_of": timestamp.isoformat(),
            "as_of_date": str(as_of_date),
            "is_trading_session": is_session,
            "last_session": str(last_session) if last_session else "",
            "last_completed_session": str(last_completed_session) if last_completed_session else "",
        }

    def _package_sessions(self, as_of_date) -> list[pd.Timestamp]:
        import pandas_market_calendars as mcal

        calendar = mcal.get_calendar(self.market)
        start = as_of_date - pd.Timedelta(days=14)
        sessions = calendar.valid_days(start_date=start, end_date=as_of_date)
        return [pd.Timestamp(session) for session in sessions]

    def _fallback_sessions(self, as_of_date) -> list[pd.Timestamp]:
        start = as_of_date - pd.Timedelta(days=14)
        return list(pd.bdate_range(start=start, end=as_of_date))
