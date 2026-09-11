import pandas as pd

from stock_lab.models import MarketRegime, PortfolioPosition
from stock_lab.position_monitor import PositionMonitor


def frame(prices):
    index = pd.bdate_range(end=pd.Timestamp("2026-08-20"), periods=len(prices))
    return pd.DataFrame({"Close": prices, "Volume": [1_000_000] * len(prices)}, index=index)


def test_position_monitor_flags_hard_stop_exit():
    positions = [
        PortfolioPosition(
            symbol="MSFT",
            market_value=93.0,
            entry_price=100.0,
            opened_at="2026-08-01",
        )
    ]

    reviews = PositionMonitor().review(
        positions,
        {"MSFT": frame([100] * 70 + [93])},
        MarketRegime(label="neutral", max_deployment=100.0),
    )

    assert reviews[0]["action"] == "exit"
    assert "hard_stop" in reviews[0]["triggers"]
    assert reviews[0]["unrealized_return"] <= -0.07


def test_position_monitor_flags_take_profit_trim():
    positions = [
        PortfolioPosition(
            symbol="MSFT",
            market_value=112.0,
            entry_price=100.0,
            opened_at="2026-08-01",
        )
    ]

    reviews = PositionMonitor().review(
        positions,
        {"MSFT": frame([100] * 70 + [112])},
        MarketRegime(label="strong", max_deployment=200.0),
    )

    assert reviews[0]["action"] == "trim"
    assert "take_profit" in reviews[0]["triggers"]


def test_position_monitor_exits_leveraged_position_in_risk_off_regime():
    positions = [
        PortfolioPosition(
            symbol="TQQQ",
            market_value=103.0,
            entry_price=100.0,
            opened_at="2026-08-19",
            sector="Leveraged ETF",
            correlation_group="leveraged_nasdaq",
        )
    ]

    reviews = PositionMonitor(leveraged=True).review(
        positions,
        {"TQQQ": frame([100] * 70 + [103])},
        MarketRegime(label="risk_off", max_deployment=0.0),
    )

    assert reviews[0]["action"] == "exit"
    assert "regime_exit" in reviews[0]["triggers"]


def test_position_monitor_marks_missing_cost_basis_for_manual_review():
    positions = [PortfolioPosition(symbol="SPY", market_value=100.0)]

    reviews = PositionMonitor().review(
        positions,
        {"SPY": frame([100] * 70 + [105])},
        MarketRegime(label="neutral", max_deployment=100.0),
    )

    assert reviews[0]["action"] == "review"
    assert "missing_entry_price" in reviews[0]["triggers"]


def test_position_monitor_time_stop_exits_stale_loser():
    positions = [
        PortfolioPosition(
            symbol="MSFT",
            market_value=99.0,
            entry_price=100.0,
            opened_at="2026-07-01",
        )
    ]

    reviews = PositionMonitor().review(
        positions,
        {"MSFT": frame([100] * 70 + [99])},
        MarketRegime(label="neutral", max_deployment=100.0),
    )

    assert reviews[0]["action"] == "exit"
    assert "time_stop_without_gain" in reviews[0]["triggers"]
