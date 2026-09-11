import pytest

from stock_lab.execution import BrokerReview, DuplicateOrder, ExecutionGate, ExecutionLedger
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


def test_execution_ledger_persists_seen_proposal_hashes(tmp_path):
    gate = ExecutionGate()
    proposed = order("MSFT", 40.0)
    approval = gate.expected_approval_phrase([proposed])
    prepared = gate.prepare_real_order(proposed, approval_text=approval)
    ledger_path = tmp_path / "execution_ledger.json"

    ledger = ExecutionLedger(ledger_path)
    ledger.record(prepared, run_id="test-run")

    reloaded = ExecutionLedger(ledger_path)
    assert proposed.proposal_hash() in reloaded.seen_proposal_hashes()

    with pytest.raises(DuplicateOrder):
        gate.prepare_real_order(
            proposed,
            approval_text=approval,
            seen_proposal_hashes=reloaded.seen_proposal_hashes(),
        )


def test_execution_ledger_records_broker_review_metadata(tmp_path):
    gate = ExecutionGate()
    proposed = order("SPY", 40.0)
    approval = gate.expected_approval_phrase([proposed])
    prepared = gate.prepare_real_order(
        proposed,
        approval_text=approval,
        broker_review=BrokerReview(
            symbol="SPY",
            reviewed_price=500.0,
            current_price=501.0,
            reviewed_at="2026-08-20T15:00:00+00:00",
            current_time="2026-08-20T15:00:30+00:00",
            review_id="review-spy",
        ),
    )
    ledger_path = tmp_path / "execution_ledger.json"

    ExecutionLedger(ledger_path).record(prepared, run_id="test-run")
    entries = ExecutionLedger(ledger_path)._load()

    assert entries[0]["broker_review"]["review_id"] == "review-spy"
    assert entries[0]["broker_review"]["price_drift_pct"] == 0.002


def test_execution_ledger_records_run_fingerprint(tmp_path):
    gate = ExecutionGate()
    proposed = order("MSFT", 40.0)
    run_fingerprint = "abc123def4567890"
    approval = gate.expected_approval_phrase([proposed], run_fingerprint=run_fingerprint)
    prepared = gate.prepare_real_order(
        proposed,
        approval_text=approval,
        run_fingerprint=run_fingerprint,
    )
    ledger_path = tmp_path / "execution_ledger.json"

    ExecutionLedger(ledger_path).record(prepared, run_id="test-run")
    entries = ExecutionLedger(ledger_path)._load()

    assert entries[0]["run_fingerprint"] == run_fingerprint
