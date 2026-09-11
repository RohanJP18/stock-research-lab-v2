import pytest

from stock_lab.models import CandidateScore, PortfolioSnapshot, RunConfig
from stock_lab.risk import RiskManager, RiskViolation


def candidate(symbol, score):
    return CandidateScore(
        symbol=symbol,
        score=score,
        momentum=score,
        catalyst=70.0,
        quality=70.0,
        technical=70.0,
        regime_fit=70.0,
        risk_liquidity=80.0,
        thesis=f"{symbol} thesis",
        invalidation=f"{symbol} invalidation",
        exit_plan=f"{symbol} exit plan",
    )


def test_risk_manager_caps_first_week_budget_and_position_size():
    cfg = RunConfig(first_week_budget=200.0, max_position_dollars=75.0, target_positions=4)
    risk = RiskManager(cfg)
    portfolio = PortfolioSnapshot(account_value=1010.0, buying_power=1010.0, cash=1010.0)

    proposals = risk.build_order_slate(
        [candidate("AAPL", 90), candidate("NVDA", 86), candidate("MSFT", 80), candidate("META", 76)],
        portfolio,
    )

    assert len(proposals) == 4
    assert sum(p.dollar_amount for p in proposals) <= 200.0
    assert max(p.dollar_amount for p in proposals) <= 75.0
    assert all(p.invalidation and p.exit_plan for p in proposals)


def test_risk_manager_rejects_missing_exit_rules():
    cfg = RunConfig()
    risk = RiskManager(cfg)
    portfolio = PortfolioSnapshot(account_value=1010.0, buying_power=1010.0, cash=1010.0)
    bad = candidate("TSLA", 90)
    bad.exit_plan = ""

    with pytest.raises(RiskViolation):
        risk.build_order_slate([bad], portfolio)


def test_risk_manager_rejects_candidate_already_below_catalyst_exit_threshold():
    cfg = RunConfig()
    risk = RiskManager(cfg)
    portfolio = PortfolioSnapshot(account_value=1010.0, buying_power=1010.0, cash=1010.0)
    bad = candidate("TSLA", 90)
    bad.catalyst = 45.0
    bad.exit_rules.min_catalyst_score = 60.0

    assert risk.build_order_slate([bad], portfolio) == []


def test_risk_manager_rejects_failed_backtest_validation():
    cfg = RunConfig()
    risk = RiskManager(cfg)
    portfolio = PortfolioSnapshot(account_value=1010.0, buying_power=1010.0, cash=1010.0)
    bad = candidate("TSLA", 90)
    bad.validation_status = "fail"
    bad.validation_reason = "Backtest validation failed: negative edge."

    assert risk.build_order_slate([bad], portfolio) == []


def test_risk_manager_never_exceeds_buying_power():
    cfg = RunConfig(first_week_budget=200.0, max_position_dollars=75.0)
    risk = RiskManager(cfg)
    portfolio = PortfolioSnapshot(account_value=100.0, buying_power=90.0, cash=90.0)

    proposals = risk.build_order_slate([candidate("QQQ", 90), candidate("SPY", 85)], portfolio)

    assert sum(p.dollar_amount for p in proposals) <= 90.0


def test_risk_manager_handles_penny_rounding_at_budget_edge():
    cfg = RunConfig(first_week_budget=200.0, max_position_dollars=75.0, target_positions=3)
    risk = RiskManager(cfg)
    portfolio = PortfolioSnapshot(account_value=1010.0, buying_power=1010.0, cash=1010.0)

    proposals = risk.build_order_slate(
        [candidate("NVDA", 90), candidate("MSFT", 88), candidate("ANET", 86)],
        portfolio,
    )

    assert round(sum(p.dollar_amount for p in proposals), 2) <= 200.0
