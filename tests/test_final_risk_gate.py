from stock_lab.final_risk_gate import FinalRiskGate
from stock_lab.models import ProposedOrder


def order(symbol="TQQQ", amount=75.0):
    return ProposedOrder(
        symbol=symbol,
        side="buy",
        dollar_amount=amount,
        order_type="market",
        thesis="thesis",
        invalidation="invalidation",
        exit_plan="exit",
        score=80,
    )


def test_final_risk_gate_allows_warning_only_flags():
    proposals = [order("A", 75), order("B", 60)]
    risk_summary = {
        "risk_flags": [
            "concentration:single_position_gt_40pct_deployed",
            "correlation:max_pairwise_gt_0.85",
        ]
    }

    decision = FinalRiskGate().apply(proposals, risk_summary)

    assert decision.accepted == proposals
    assert decision.blocked == []
    assert decision.status == "passed_with_warnings"


def test_final_risk_gate_blocks_hard_risk_flags():
    proposals = [order("TQQQ", 150), order("SOXL", 125)]
    risk_summary = {
        "risk_flags": [
            "stress:worst_case_gt_3pct_account",
            "concentration:single_position_gt_40pct_deployed",
        ]
    }

    decision = FinalRiskGate().apply(proposals, risk_summary)

    assert decision.accepted == []
    assert decision.blocked == proposals
    assert decision.status == "blocked"
    assert "stress:worst_case_gt_3pct_account" in decision.blocking_flags


def test_final_risk_gate_blocks_existing_exposure_stacking_flags():
    proposals = [order("AMD", 50)]
    risk_summary = {
        "risk_flags": [
            "sector:combined_gt_40pct_account",
            "correlation:combined_gt_50pct_account",
        ]
    }

    decision = FinalRiskGate().apply(proposals, risk_summary)

    assert decision.accepted == []
    assert decision.blocked == proposals
    assert decision.status == "blocked"
    assert "sector:combined_gt_40pct_account" in decision.blocking_flags


def test_final_risk_gate_marks_empty_slate_as_no_orders():
    decision = FinalRiskGate().apply([], {"risk_flags": []})

    assert decision.status == "no_orders"
    assert decision.accepted == []
    assert decision.blocked == []
