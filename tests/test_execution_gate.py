import pytest

from stock_lab.execution import ApprovalRequired, ExecutionGate
from stock_lab.models import ProposedOrder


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

