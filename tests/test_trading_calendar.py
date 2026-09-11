import pandas as pd

from stock_lab.trading_calendar import TradingCalendar


def test_trading_calendar_identifies_open_session():
    state = TradingCalendar().session_state(pd.Timestamp("2026-08-20 12:00", tz="America/New_York"))

    assert state["market"] == "NYSE"
    assert state["as_of_date"] == "2026-08-20"
    assert state["is_trading_session"] is True
    assert state["last_session"] == "2026-08-20"
    assert state["last_completed_session"] == "2026-08-19"


def test_trading_calendar_finds_last_session_for_weekend():
    state = TradingCalendar().session_state(pd.Timestamp("2026-08-16 12:00", tz="America/New_York"))

    assert state["is_trading_session"] is False
    assert state["last_session"] == "2026-08-14"
    assert state["last_completed_session"] == "2026-08-14"


def test_trading_calendar_respects_us_market_holiday():
    state = TradingCalendar().session_state(pd.Timestamp("2026-11-26 12:00", tz="America/New_York"))

    assert state["is_trading_session"] is False
    assert state["last_session"] == "2026-11-25"
