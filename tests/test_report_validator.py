import pytest

from stock_lab.execution import ExecutionGate
from stock_lab.models import CandidateScore, PortfolioPosition, PortfolioSnapshot, ProposedOrder, ResearchReport, RunConfig
from stock_lab.report_validator import ReportValidationError, validate_report


def order(symbol="MSFT", amount=50.0):
    return ProposedOrder(
        symbol=symbol,
        side="buy",
        dollar_amount=amount,
        order_type="market",
        thesis="thesis",
        invalidation="invalidation",
        exit_plan="exit",
        score=82.0,
    )


def candidate(symbol="MSFT", validation_status="pass"):
    return CandidateScore(
        symbol=symbol,
        score=82.0,
        momentum=80.0,
        catalyst=75.0,
        quality=70.0,
        technical=80.0,
        regime_fit=70.0,
        risk_liquidity=85.0,
        thesis="thesis",
        invalidation="invalidation",
        exit_plan="exit",
        validation_status=validation_status,
    )


def valid_report():
    proposed = order()
    run_fingerprint = "abc123def4567890"
    return ResearchReport(
        config=RunConfig(),
        portfolio=PortfolioSnapshot(account_value=1000.0, buying_power=900.0, cash=900.0),
        candidates=[candidate()],
        proposals=[proposed],
        execution_approval_phrase=ExecutionGate().expected_approval_phrase(
            [proposed],
            run_fingerprint=run_fingerprint,
        ),
        notes=["Dry-run only"],
        audit={
            "run_fingerprint": run_fingerprint,
            "config_fingerprint": "cfg123def4567890",
            "data_fingerprint": "data23def4567890",
        },
        portfolio_risk={"total_deployment": 50.0, "risk_flags": []},
        risk_gate={"status": "passed", "accepted_count": 1, "blocked_count": 0},
        strategy_sweep={
            "symbols_analyzed": [
                {
                    "symbol": "MSFT",
                    "variants_tested": 1,
                    "best_variant": {
                        "variant_id": "hold3_stop5%_tp10%",
                        "out_of_sample_positive_ratio": 0.67,
                        "out_of_sample_worst_return": -0.02,
                        "robustness_score": 31.0,
                    },
                }
            ]
        },
    )


def test_report_validator_accepts_safe_report():
    validate_report(valid_report())


def test_report_validator_rejects_stale_unbound_approval_phrase():
    report = valid_report()
    report.execution_approval_phrase = "Approve exact orders: BUY $50.00 MSFT"

    with pytest.raises(ReportValidationError, match="approval phrase"):
        validate_report(report)


def test_report_validator_rejects_proposed_failed_validation_candidate():
    report = valid_report()
    report.candidates[0].validation_status = "fail"

    with pytest.raises(ReportValidationError, match="failed validation"):
        validate_report(report)


def test_report_validator_rejects_bad_no_order_approval_phrase():
    report = ResearchReport(
        config=RunConfig(),
        portfolio=PortfolioSnapshot(account_value=1000.0, buying_power=900.0, cash=900.0),
        candidates=[],
        proposals=[],
        execution_approval_phrase="Approve whatever",
        notes=["Dry-run only"],
        audit={
            "run_fingerprint": "abc123def4567890",
            "config_fingerprint": "cfg123def4567890",
            "data_fingerprint": "data23def4567890",
        },
        portfolio_risk={"total_deployment": 0.0, "risk_flags": []},
        risk_gate={"status": "no_orders", "accepted_count": 0, "blocked_count": 0},
    )

    with pytest.raises(ReportValidationError, match="No orders proposed"):
        validate_report(report)


def test_report_validator_allows_blocked_report_to_preserve_pre_gate_deployment():
    report = valid_report()
    report.proposals = []
    report.execution_approval_phrase = "No orders proposed"
    report.portfolio_risk["total_deployment"] = 50.0
    report.risk_gate = {"status": "blocked", "accepted_count": 0, "blocked_count": 1}

    validate_report(report)


def test_report_validator_rejects_deployment_mismatch():
    report = valid_report()
    report.portfolio_risk["total_deployment"] = 40.0

    with pytest.raises(ReportValidationError, match="deployment"):
        validate_report(report)


def test_report_validator_rejects_incomplete_strategy_sweep_best_variant():
    report = valid_report()
    del report.strategy_sweep["symbols_analyzed"][0]["best_variant"]["robustness_score"]

    with pytest.raises(ReportValidationError, match="strategy sweep"):
        validate_report(report)


def test_report_validator_rejects_account_risk_flags_missing_from_portfolio_flags():
    report = valid_report()
    report.proposals = []
    report.execution_approval_phrase = "No orders proposed"
    report.portfolio_risk = {
        "total_deployment": 50.0,
        "risk_flags": [],
        "account_risk": {
            "trading_allowed": False,
            "risk_flags": ["account:consecutive_losses_gte_3"],
        },
    }
    report.risk_gate = {"status": "blocked", "accepted_count": 0, "blocked_count": 1}

    with pytest.raises(ReportValidationError, match="account risk"):
        validate_report(report)


def test_report_validator_rejects_passed_report_when_account_risk_pauses_trading():
    report = valid_report()
    report.portfolio_risk["risk_flags"] = ["account:consecutive_losses_gte_3"]
    report.portfolio_risk["account_risk"] = {
        "trading_allowed": False,
        "risk_flags": ["account:consecutive_losses_gte_3"],
    }

    with pytest.raises(ReportValidationError, match="account risk"):
        validate_report(report)


def test_report_validator_rejects_invalid_position_review_action():
    report = valid_report()
    report.portfolio.positions = [
        PortfolioPosition(symbol="MSFT", market_value=50.0, entry_price=100.0),
    ]
    report.position_reviews = [
        {
            "symbol": "MSFT",
            "action": "panic",
            "triggers": ["hard_stop"],
            "reason": "bad",
            "current_price": 92.0,
        }
    ]

    with pytest.raises(ReportValidationError, match="position review"):
        validate_report(report)


def test_report_validator_rejects_position_review_without_matching_position():
    report = valid_report()
    report.position_reviews = [
        {
            "symbol": "AAPL",
            "action": "hold",
            "triggers": ["none"],
            "reason": "Hold.",
            "current_price": 200.0,
        }
    ]

    with pytest.raises(ReportValidationError, match="position review"):
        validate_report(report)
