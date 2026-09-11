import pandas as pd
import pytest

from stock_lab.data import CachedDataProvider, DataProvider, YFinanceDataProvider, validate_price_history


class CountingProvider(DataProvider):
    def __init__(self):
        self.calls = []

    def get_price_history(self, symbols, lookback_days):
        self.calls.append((list(symbols), lookback_days))
        dates = pd.bdate_range("2026-01-01", periods=60)
        return {
            symbol: pd.DataFrame(
                {"Close": [100.0] * 60, "Volume": [1_000_000] * 60},
                index=dates,
            )
            for symbol in symbols
        }


def test_cached_provider_reuses_one_snapshot_for_downstream_calls():
    upstream = CountingProvider()
    provider = CachedDataProvider(upstream)

    first = provider.get_price_history(["A", "B"], lookback_days=180)
    second = provider.get_price_history(["B", "A"], lookback_days=180)

    assert set(first) == {"A", "B"}
    assert set(second) == {"A", "B"}
    assert len(upstream.calls) == 1


def test_yfinance_adapter_drops_incomplete_current_session(monkeypatch):
    class FakeCalendar:
        def session_state(self):
            return {
                "is_trading_session": True,
                "last_session": "2026-09-10",
                "last_completed_session": "2026-09-09",
                "as_of_date": "2026-09-10",
            }

    frame = pd.DataFrame(
        {"Close": [100.0, 101.0], "Volume": [1_000_000, 100_000]},
        index=pd.to_datetime(["2026-09-09", "2026-09-10"]),
    )
    monkeypatch.setattr("stock_lab.data.TradingCalendar", FakeCalendar)

    trimmed = YFinanceDataProvider()._drop_incomplete_session(frame)

    assert trimmed.index.tolist() == [pd.Timestamp("2026-09-09")]


def test_yfinance_adapter_normalizes_multiindex_download_shape():
    dates = pd.bdate_range("2026-01-01", periods=3)
    frame = pd.DataFrame(
        {
            ("Close", "NVDA"): [100.0, 101.0, 102.0],
            ("Volume", "NVDA"): [1_000_000, 1_100_000, 1_200_000],
        },
        index=dates,
    )
    frame.columns = pd.MultiIndex.from_tuples(frame.columns, names=["Price", "Ticker"])
    adapter = YFinanceDataProvider()

    close = adapter._series(frame, "Close", "NVDA")
    volume = adapter._series(frame, "Volume", "NVDA")

    assert close.tolist() == [100.0, 101.0, 102.0]
    assert volume.tolist() == [1_000_000.0, 1_100_000.0, 1_200_000.0]


def test_validate_price_history_rejects_duplicate_or_unsorted_dates():
    duplicate = pd.DataFrame(
        {"Close": [100.0, 101.0, 102.0] * 20, "Volume": [1000] * 60},
        index=list(pd.bdate_range("2026-01-01", periods=30)) + list(pd.bdate_range("2026-01-01", periods=30)),
    )

    with pytest.raises(ValueError, match="duplicate"):
        validate_price_history({"BAD": duplicate})

    unsorted = pd.DataFrame(
        {"Close": [100.0 + idx for idx in range(60)], "Volume": [1000] * 60},
        index=pd.bdate_range("2026-01-01", periods=60),
    ).iloc[::-1]

    with pytest.raises(ValueError, match="sorted"):
        validate_price_history({"BAD": unsorted})


def test_validate_price_history_rejects_missing_or_stale_data():
    missing = pd.DataFrame(
        {"Close": [100.0 + idx for idx in range(59)] + [None], "Volume": [1000] * 60},
        index=pd.bdate_range("2026-01-01", periods=60),
    )

    with pytest.raises(ValueError, match="missing"):
        validate_price_history({"BAD": missing})

    stale = pd.DataFrame(
        {"Close": [100.0 + idx for idx in range(60)], "Volume": [1000] * 60},
        index=pd.bdate_range("2024-01-01", periods=60),
    )

    with pytest.raises(ValueError, match="stale"):
        validate_price_history({"STALE": stale}, max_staleness_days=10, as_of=pd.Timestamp("2026-08-20"))


def test_validate_price_history_rejects_data_before_required_session():
    frame = pd.DataFrame(
        {"Close": [100.0 + idx for idx in range(60)], "Volume": [1000] * 60},
        index=pd.bdate_range(end="2026-08-19", periods=60),
    )

    with pytest.raises(ValueError, match="latest required trading session"):
        validate_price_history({"STALE": frame}, min_latest_date=pd.Timestamp("2026-08-20"))
