import pandas as pd

from stock_lab.data import YFinanceDataProvider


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

