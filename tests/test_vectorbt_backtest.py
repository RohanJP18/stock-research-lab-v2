import math

import pandas as pd

from stock_lab.leveraged import LeveragedETFConfig
from stock_lab.vectorbt_backtest import VectorBTLeveragedBacktester, VectorBTStockBacktester


def frame(prices, volume=5_000_000):
    index = pd.bdate_range(end=pd.Timestamp("2026-08-20"), periods=len(prices))
    return pd.DataFrame({"Close": prices, "Volume": [volume] * len(prices)}, index=index)


def test_vectorbt_backtester_builds_no_lookahead_entries():
    prices = [100] * 60 + [96, 92, 90, 91, 94, 97, 101, 104, 108, 112]
    close = frame(prices)["Close"]
    backtester = VectorBTLeveragedBacktester(LeveragedETFConfig())

    raw = backtester.build_raw_entries(close)
    shifted = backtester.build_entries(close)

    assert shifted.iloc[0] is False or shifted.iloc[0] == False
    assert shifted.equals(raw.shift(1, fill_value=False).astype(bool))


def test_vectorbt_backtester_returns_trade_metrics_from_real_vectorbt():
    prices = [100] * 40 + [96, 92, 90, 91, 94, 97, 101, 104, 108, 112] + list(range(113, 173))
    history = frame(prices)
    cfg = LeveragedETFConfig(max_hold_days=4, hard_stop_pct=-0.05, take_profit_trim_pct=0.10)
    backtester = VectorBTLeveragedBacktester(cfg)

    result = backtester.run_symbol("TQQQ", history)

    assert result.engine == "vectorbt"
    assert result.symbol == "TQQQ"
    assert result.total_trades >= 1
    assert math.isfinite(result.total_return)
    assert result.max_drawdown <= 0
    assert 0 <= result.win_rate <= 1
    assert result.exposure_time >= 0
    assert math.isfinite(result.benchmark_return)
    assert math.isfinite(result.excess_return)
    assert result.validation_status in {"pass", "watch", "fail"}
    assert result.validation_reason
    assert result.analytics["engine"] == "quantstats"
    assert "sortino_ratio" in result.analytics
    assert "conditional_value_at_risk_95" in result.analytics
    assert len(result.walk_forward_windows) >= 2
    assert all("total_return" in window for window in result.walk_forward_windows)
    assert 0 <= result.positive_window_ratio <= 1
    assert math.isfinite(result.avg_window_return)
    assert math.isfinite(result.worst_window_return)


def test_vectorbt_backtester_handles_no_signal_without_fake_trades():
    history = frame([100] * 100)
    result = VectorBTLeveragedBacktester(LeveragedETFConfig()).run_symbol("TQQQ", history)

    assert result.total_trades == 0
    assert result.total_return == 0.0
    assert result.win_rate == 0.0
    assert result.validation_status == "fail"
    assert "No qualifying trades" in result.validation_reason
    assert result.analytics["observations"] == 0
    assert result.positive_window_ratio == 0.0
    assert result.worst_window_return == 0.0


def test_vectorbt_backtester_flags_negative_edge_as_failed_validation():
    prices = [100] * 65 + [106, 102, 98, 94, 90, 91, 92, 93, 94, 95]
    history = frame(prices)
    cfg = LeveragedETFConfig(max_hold_days=4, hard_stop_pct=-0.05, take_profit_trim_pct=0.10)

    result = VectorBTLeveragedBacktester(cfg).run_symbol("TQQQ", history)

    assert result.validation_status == "fail"
    assert "negative" in result.validation_reason.lower() or "profit factor" in result.validation_reason.lower()


def test_vectorbt_backtester_flags_unstable_walk_forward_as_watch():
    prices = (
        [100] * 70
        + list(range(101, 150))
        + [150, 148, 146, 144, 142, 140, 139, 138, 137, 136] * 5
        + list(range(137, 200))
    )
    history = frame(prices)
    cfg = LeveragedETFConfig(max_hold_days=4, hard_stop_pct=-0.05, take_profit_trim_pct=0.10)

    result = VectorBTLeveragedBacktester(cfg).run_symbol("TQQQ", history)

    assert result.walk_forward_windows
    assert result.positive_window_ratio < 1.0
    assert result.validation_status in {"watch", "fail"}
    assert (
        "window" in result.validation_reason.lower()
        or "negative" in result.validation_reason.lower()
        or "profit factor" in result.validation_reason.lower()
    )


def test_vectorbt_stock_backtester_builds_no_lookahead_entries():
    prices = [100] * 60 + list(range(101, 135))
    close = frame(prices)["Close"]
    backtester = VectorBTStockBacktester()

    raw = backtester.build_raw_entries(close)
    shifted = backtester.build_entries(close)

    assert shifted.equals(raw.shift(1, fill_value=False).astype(bool))


def test_vectorbt_stock_backtester_returns_strategy_metrics():
    prices = [100] * 70 + list(range(101, 145)) + [144, 146, 148, 150, 153, 156, 160]
    result = VectorBTStockBacktester(max_hold_days=8).run_symbol("MSFT", frame(prices))

    assert result.engine == "vectorbt"
    assert result.symbol == "MSFT"
    assert result.total_trades >= 1
    assert math.isfinite(result.total_return)
    assert result.max_drawdown <= 0
    assert 0 <= result.win_rate <= 1
    assert math.isfinite(result.profit_factor)
    assert result.validation_status in {"pass", "watch", "fail"}
    assert result.analytics["engine"] == "quantstats"
    assert "calmar_ratio" in result.analytics
    assert result.walk_forward_windows


def test_vectorbt_stock_backtester_handles_no_signal_without_fake_trades():
    result = VectorBTStockBacktester().run_symbol("FLAT", frame([100] * 120))

    assert result.total_trades == 0
    assert result.total_return == 0.0
    assert result.validation_status == "fail"
    assert "No qualifying trades" in result.validation_reason


def test_vectorbt_stock_backtester_flags_negative_edge_as_failed_validation():
    prices = [100] * 70 + [101, 103, 105, 107, 109, 111, 108, 104, 99, 94, 90, 88, 86, 84, 82]
    result = VectorBTStockBacktester(max_hold_days=8, hard_stop_pct=-0.07).run_symbol("DROP", frame(prices))

    assert result.validation_status == "fail"
    assert "negative" in result.validation_reason.lower() or "profit factor" in result.validation_reason.lower()
