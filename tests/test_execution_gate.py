import pytest

from stock_lab.decision_ledger import DecisionLedger
from stock_lab.execution import ApprovalRequired, BrokerReview, ExecutionGate, PreflightRejected
from stock_lab.models import CandidateScore, PortfolioSnapshot, ProposedOrder, ResearchReport, RunConfig


def test_execution_gate_blocks_unapproved_real_order():
    gate = ExecutionGate()
    order = ProposedOrder(
        symbol="NVDA",
        side="buy",
        dollar_amount=60.0,
        order_type="market",
        thesis="Strong quality momentum setup.",
        invalidation="Close below 20-day trend.",
        exit_plan="Trim into 8% gain or exit on invalidation.",
        score=82.0,
    )

    with pytest.raises(ApprovalRequired):
        gate.prepare_real_order(order)


def test_execution_gate_requires_exact_approval_phrase():
    gate = ExecutionGate()
    order = ProposedOrder(
        symbol="MSFT",
        side="buy",
        dollar_amount=50.0,
        order_type="market",
        thesis="High-quality trend continuation.",
        invalidation="Break below support.",
        exit_plan="Review after 5 trading days.",
        score=78.0,
    )

    assert gate.expected_approval_phrase([order]) == "Approve exact orders: BUY $50.00 MSFT"

    with pytest.raises(ApprovalRequired):
        gate.prepare_real_order(order, approval_text="yes")

    prepared = gate.prepare_real_order(
        order,
        approval_text="Approve exact orders: BUY $50.00 MSFT",
    )
    assert prepared["symbol"] == "MSFT"
    assert prepared["side"] == "buy"


def test_execution_gate_can_bind_approval_to_run_fingerprint():
    gate = ExecutionGate()
    order = ProposedOrder(
        symbol="MSFT",
        side="buy",
        dollar_amount=50.0,
        order_type="market",
        thesis="High-quality trend continuation.",
        invalidation="Break below support.",
        exit_plan="Review after 5 trading days.",
        score=78.0,
    )
    run_fingerprint = "abc123def4567890"
    approval = gate.expected_approval_phrase([order], run_fingerprint=run_fingerprint)

    assert approval == "Approve exact orders: RUN abc123def4567890; BUY $50.00 MSFT"

    with pytest.raises(ApprovalRequired):
        gate.prepare_real_order(
            order,
            approval_text="Approve exact orders: BUY $50.00 MSFT",
            run_fingerprint=run_fingerprint,
        )

    prepared = gate.prepare_real_order(
        order,
        approval_text=approval,
        run_fingerprint=run_fingerprint,
    )

    assert prepared["run_fingerprint"] == run_fingerprint


def test_execution_gate_attaches_fresh_broker_review():
    gate = ExecutionGate(max_review_age_seconds=60)
    order = ProposedOrder(
        symbol="MSFT",
        side="buy",
        dollar_amount=50.0,
        order_type="market",
        thesis="High-quality trend continuation.",
        invalidation="Break below support.",
        exit_plan="Review after 5 trading days.",
        score=78.0,
    )
    approval = gate.expected_approval_phrase([order])
    review = BrokerReview(
        symbol="MSFT",
        reviewed_price=100.0,
        current_price=100.5,
        reviewed_at="2026-08-20T15:00:00+00:00",
        current_time="2026-08-20T15:00:30+00:00",
        review_id="review-123",
    )

    prepared = gate.prepare_real_order(order, approval_text=approval, broker_review=review)

    assert prepared["broker_review"]["review_id"] == "review-123"
    assert prepared["broker_review"]["price_drift_pct"] == 0.005


def test_execution_gate_strict_mode_requires_broker_review():
    gate = ExecutionGate(require_broker_review=True)
    order = ProposedOrder(
        symbol="MSFT",
        side="buy",
        dollar_amount=50.0,
        order_type="market",
        thesis="High-quality trend continuation.",
        invalidation="Break below support.",
        exit_plan="Review after 5 trading days.",
        score=78.0,
    )
    approval = gate.expected_approval_phrase([order], run_fingerprint="abc123def4567890")

    with pytest.raises(PreflightRejected, match="Broker review is required"):
        gate.prepare_real_order(
            order,
            approval_text=approval,
            run_fingerprint="abc123def4567890",
        )


def test_execution_gate_strict_mode_accepts_fresh_broker_review():
    gate = ExecutionGate(require_broker_review=True, max_review_age_seconds=60)
    order = ProposedOrder(
        symbol="MSFT",
        side="buy",
        dollar_amount=50.0,
        order_type="market",
        thesis="High-quality trend continuation.",
        invalidation="Break below support.",
        exit_plan="Review after 5 trading days.",
        score=78.0,
    )
    approval = gate.expected_approval_phrase([order], run_fingerprint="abc123def4567890")

    prepared = gate.prepare_real_order(
        order,
        approval_text=approval,
        run_fingerprint="abc123def4567890",
        broker_review=BrokerReview(
            symbol="MSFT",
            reviewed_price=100.0,
            current_price=100.1,
            reviewed_at="2026-08-20T15:00:00+00:00",
            current_time="2026-08-20T15:00:30+00:00",
            review_id="review-msft",
        ),
    )

    assert prepared["broker_review"]["review_id"] == "review-msft"


def test_execution_gate_rejects_stale_broker_review():
    gate = ExecutionGate(max_review_age_seconds=60)
    order = ProposedOrder(
        symbol="MSFT",
        side="buy",
        dollar_amount=50.0,
        order_type="market",
        thesis="thesis",
        invalidation="invalidation",
        exit_plan="exit",
        score=78.0,
    )
    approval = gate.expected_approval_phrase([order])
    review = BrokerReview(
        symbol="MSFT",
        reviewed_price=100.0,
        current_price=100.1,
        reviewed_at="2026-08-20T15:00:00+00:00",
        current_time="2026-08-20T15:02:01+00:00",
        review_id="review-123",
    )

    with pytest.raises(PreflightRejected, match="stale"):
        gate.prepare_real_order(order, approval_text=approval, broker_review=review)


def test_execution_gate_rejects_symbol_mismatch_and_price_drift():
    gate = ExecutionGate(max_price_drift_pct=0.01)
    order = ProposedOrder(
        symbol="MSFT",
        side="buy",
        dollar_amount=50.0,
        order_type="market",
        thesis="thesis",
        invalidation="invalidation",
        exit_plan="exit",
        score=78.0,
    )
    approval = gate.expected_approval_phrase([order])

    with pytest.raises(PreflightRejected, match="symbol"):
        gate.prepare_real_order(
            order,
            approval_text=approval,
            broker_review=BrokerReview(
                symbol="AAPL",
                reviewed_price=100.0,
                current_price=100.0,
                reviewed_at="2026-08-20T15:00:00+00:00",
                current_time="2026-08-20T15:00:20+00:00",
            ),
        )

    with pytest.raises(PreflightRejected, match="drift"):
        gate.prepare_real_order(
            order,
            approval_text=approval,
            broker_review=BrokerReview(
                symbol="MSFT",
                reviewed_price=100.0,
                current_price=103.0,
                reviewed_at="2026-08-20T15:00:00+00:00",
                current_time="2026-08-20T15:00:20+00:00",
            ),
        )


def test_execution_gate_strict_mode_requires_decision_record():
    gate = ExecutionGate(require_decision_record=True)
    proposed = _report_order()
    run_fingerprint = "abc123def4567890"
    approval = gate.expected_approval_phrase([proposed], run_fingerprint=run_fingerprint)

    with pytest.raises(PreflightRejected, match="Decision ledger"):
        gate.prepare_real_order(
            proposed,
            approval_text=approval,
            run_fingerprint=run_fingerprint,
        )


def test_execution_gate_accepts_verified_decision_record(tmp_path):
    report = _report_with_order()
    ledger = DecisionLedger(tmp_path / "decision_ledger.json")
    ledger.record_report(report)
    decision_record = ledger.verify_report(report)
    gate = ExecutionGate(require_decision_record=True)

    prepared = gate.prepare_real_order(
        report.proposals[0],
        approval_text=report.execution_approval_phrase,
        full_slate=report.proposals,
        run_fingerprint=report.audit["run_fingerprint"],
        decision_record=decision_record,
    )

    assert prepared["decision_hash"] == decision_record["decision_hash"]


def test_execution_gate_rejects_mismatched_decision_record(tmp_path):
    report = _report_with_order()
    ledger = DecisionLedger(tmp_path / "decision_ledger.json")
    ledger.record_report(report)
    decision_record = ledger.verify_report(report)
    decision_record = {**decision_record, "run_fingerprint": "ffff23def4567890"}
    gate = ExecutionGate(require_decision_record=True)

    with pytest.raises(PreflightRejected, match="run fingerprint"):
        gate.prepare_real_order(
            report.proposals[0],
            approval_text=report.execution_approval_phrase,
            full_slate=report.proposals,
            run_fingerprint=report.audit["run_fingerprint"],
            decision_record=decision_record,
        )


def _report_order() -> ProposedOrder:
    return ProposedOrder(
        symbol="MSFT",
        side="buy",
        dollar_amount=50.0,
        order_type="market",
        thesis="High-quality trend continuation.",
        invalidation="Break below support.",
        exit_plan="Review after 5 trading days.",
        score=78.0,
    )


def _report_with_order() -> ResearchReport:
    proposed = _report_order()
    run_fingerprint = "abc123def4567890"
    return ResearchReport(
        config=RunConfig(),
        portfolio=PortfolioSnapshot(account_value=1000.0, buying_power=900.0, cash=900.0),
        candidates=[
            CandidateScore(
                symbol="MSFT",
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
                validation_status="pass",
            )
        ],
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
    )
