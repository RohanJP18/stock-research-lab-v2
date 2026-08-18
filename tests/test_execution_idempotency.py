import pytest

from stock_lab.execution import DuplicateOrder, ExecutionGate
from stock_lab.models import ProposedOrder


def order(symbol="AMD", amount=60.0):
    return ProposedOrder(
        symbol=symbol,
        side="buy",
        dollar_amount=amount,
        order_type="market",
        thesis="thesis",
        invalidation="invalidation",
        exit_plan="exit",
        score=85,
    )


def test_execution_gate_rejects_duplicate_logical_order():
    gate = ExecutionGate()
    proposed = order()
    approval = gate.expected_approval_phrase([proposed])
    seen = {proposed.proposal_hash()}

    with pytest.raises(DuplicateOrder):
        gate.prepare_real_order(proposed, approval_text=approval, seen_proposal_hashes=seen)


def test_execution_gate_attaches_stable_idempotency_key():
    gate = ExecutionGate()
    proposed = order("AMD", 60.0)
    approval = gate.expected_approval_phrase([proposed])

    first = gate.prepare_real_order(proposed, approval_text=approval)
    second = gate.prepare_real_order(proposed, approval_text=approval)

    assert first["ref_id"] == second["ref_id"]
    assert first["proposal_hash"] == second["proposal_hash"]

