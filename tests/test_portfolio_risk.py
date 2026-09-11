import pandas as pd

from stock_lab.models import PortfolioPosition, PortfolioSnapshot, ProposedOrder
from stock_lab.portfolio_risk import build_portfolio_risk_summary


def order(symbol, amount, sector="Technology", group="growth"):
    return ProposedOrder(
        symbol=symbol,
        side="buy",
        dollar_amount=amount,
        order_type="market",
        thesis="thesis",
        invalidation="invalidation",
        exit_plan="exit",
        score=80,
        sector=sector,
        correlation_group=group,
    )


def history(values):
    return pd.DataFrame(
        {"Close": values, "Volume": [1_000_000] * len(values)},
        index=pd.bdate_range("2026-01-01", periods=len(values)),
    )


def test_portfolio_risk_summary_scores_deployment_and_concentration():
    portfolio = PortfolioSnapshot(account_value=1000, buying_power=800, cash=800)
    proposals = [
        order("A", 75, sector="Technology", group="ai"),
        order("B", 60, sector="Technology", group="ai"),
        order("C", 40, sector="Healthcare", group="bio"),
    ]

    summary = build_portfolio_risk_summary(proposals, portfolio, histories={})

    assert summary["total_deployment"] == 175.0
    assert summary["deployment_pct_account"] == 0.175
    assert summary["max_single_position_pct_deployed"] == 0.4286
    assert summary["sector_exposure"]["Technology"] == 135.0
    assert summary["correlation_group_exposure"]["ai"] == 135.0
    assert "concentration:single_position_gt_40pct_deployed" in summary["risk_flags"]
    assert "stress_tests" in summary
    assert summary["stress_tests"]["market_shock_-5pct"]["estimated_pnl"] == -8.75
    assert summary["stress_tests"]["leveraged_gap_-12pct"]["estimated_account_impact_pct"] == -0.021


def test_portfolio_risk_summary_detects_high_pairwise_correlation():
    portfolio = PortfolioSnapshot(account_value=1000, buying_power=800, cash=800)
    proposals = [order("A", 50), order("B", 50)]
    histories = {
        "A": history([100, 102, 104, 106, 108, 110, 112]),
        "B": history([50, 51, 52, 53, 54, 55, 56]),
    }

    summary = build_portfolio_risk_summary(proposals, portfolio, histories=histories)

    assert summary["max_pairwise_correlation"] > 0.95
    assert "correlation:max_pairwise_gt_0.85" in summary["risk_flags"]


def test_portfolio_risk_summary_flags_large_stress_loss():
    portfolio = PortfolioSnapshot(account_value=1000, buying_power=800, cash=800)
    proposals = [
        order("TQQQ", 150, sector="Leveraged ETF", group="nasdaq_growth"),
        order("SOXL", 125, sector="Leveraged ETF", group="semiconductors"),
    ]

    summary = build_portfolio_risk_summary(proposals, portfolio, histories={})

    assert summary["worst_stress"]["scenario"] == "leveraged_gap_-12pct"
    assert summary["worst_stress"]["estimated_pnl"] == -33.0
    assert "stress:worst_case_gt_3pct_account" in summary["risk_flags"]


def test_portfolio_risk_summary_handles_empty_slate():
    summary = build_portfolio_risk_summary(
        [],
        PortfolioSnapshot(account_value=1000, buying_power=800, cash=800),
        histories={},
    )

    assert summary["total_deployment"] == 0.0
    assert summary["risk_flags"] == []


def test_portfolio_risk_summary_includes_existing_position_exposure():
    portfolio = PortfolioSnapshot(
        account_value=1000,
        buying_power=700,
        cash=700,
        positions=[
            PortfolioPosition(symbol="NVDA", market_value=250, sector="Technology", correlation_group="ai_semis"),
        ],
    )
    proposals = [order("AMD", 50, sector="Technology", group="ai_semis")]

    summary = build_portfolio_risk_summary(proposals, portfolio, histories={})

    assert summary["existing_position_value"] == 250.0
    assert summary["existing_sector_exposure"]["Technology"] == 250.0
    assert summary["combined_sector_exposure"]["Technology"] == 300.0
    assert summary["combined_correlation_group_exposure"]["ai_semis"] == 300.0


def test_portfolio_risk_stress_tests_include_existing_positions():
    portfolio = PortfolioSnapshot(
        account_value=1000,
        buying_power=700,
        cash=700,
        positions=[
            PortfolioPosition(symbol="NVDA", market_value=250, sector="Technology", correlation_group="ai_semis"),
        ],
    )
    proposals = [order("AMD", 50, sector="Technology", group="ai_semis")]

    summary = build_portfolio_risk_summary(proposals, portfolio, histories={})

    assert summary["stress_base_value"] == 300.0
    assert summary["stress_base_includes_existing_positions"] is True
    assert summary["stress_tests"]["market_shock_-5pct"]["estimated_pnl"] == -15.0
    assert summary["stress_tests"]["leveraged_gap_-12pct"]["estimated_account_impact_pct"] == -0.036
    assert "stress:worst_case_gt_3pct_account" in summary["risk_flags"]


def test_portfolio_risk_summary_flags_stacking_into_crowded_existing_group():
    portfolio = PortfolioSnapshot(
        account_value=1000,
        buying_power=700,
        cash=700,
        positions=[
            PortfolioPosition(symbol="NVDA", market_value=480, sector="Technology", correlation_group="ai_semis"),
        ],
    )
    proposals = [order("AMD", 50, sector="Technology", group="ai_semis")]

    summary = build_portfolio_risk_summary(proposals, portfolio, histories={})

    assert "sector:combined_gt_40pct_account" in summary["risk_flags"]
    assert "correlation:combined_gt_50pct_account" in summary["risk_flags"]
