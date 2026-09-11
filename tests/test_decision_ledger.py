import json

import pytest

from stock_lab.decision_ledger import DecisionLedger, ReplayVerificationError, report_decision_hash
from stock_lab.execution import ExecutionGate
from stock_lab.models import CandidateScore, PortfolioSnapshot, ProposedOrder, ResearchReport, RunConfig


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


def report_with_proposal():
    proposed = order()
    run_fingerprint = "abc123def4567890"
    return ResearchReport(
        config=RunConfig(created_at="2026-08-20T01:00:00+00:00"),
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
            "generated_at": "2026-08-20T14:00:00+00:00",
            "run_fingerprint": run_fingerprint,
            "config_fingerprint": "cfg123def4567890",
            "data_fingerprint": "data23def4567890",
        },
        portfolio_risk={"total_deployment": 50.0, "risk_flags": []},
        risk_gate={"status": "passed", "accepted_count": 1, "blocked_count": 0},
    )


def test_report_decision_hash_ignores_volatile_generation_times():
    first = report_with_proposal()
    second = report_with_proposal()
    second.config.created_at = "2026-08-20T02:00:00+00:00"
    second.audit["generated_at"] = "2026-08-20T15:00:00+00:00"

    assert report_decision_hash(first) == report_decision_hash(second)


def test_decision_ledger_records_and_replays_exact_report(tmp_path):
    ledger = DecisionLedger(tmp_path / "decision_ledger.json")
    report = report_with_proposal()

    entry = ledger.record_report(report, run_label="daily-stock")
    replay = ledger.verify_report(report)

    assert entry["run_label"] == "daily-stock"
    assert entry["decision_hash"] == replay["decision_hash"]
    assert entry["run_fingerprint"] == "abc123def4567890"
    assert entry["proposal_hashes"] == [report.proposals[0].proposal_hash()]
    assert len(entry["record_hash"]) == 64


def test_decision_ledger_can_replay_verify_saved_report_json(tmp_path):
    ledger = DecisionLedger(tmp_path / "decision_ledger.json")
    report = report_with_proposal()
    report_path = tmp_path / "report.json"
    report_path.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    ledger.record_report(report)

    replay = ledger.verify_report_file(report_path)

    assert replay["run_fingerprint"] == report.audit["run_fingerprint"]


def test_decision_ledger_rejects_tampered_saved_report_json(tmp_path):
    ledger = DecisionLedger(tmp_path / "decision_ledger.json")
    report = report_with_proposal()
    report_path = tmp_path / "report.json"
    ledger.record_report(report)
    payload = report.to_dict()
    payload["proposals"][0]["dollar_amount"] = 55.0
    report_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    with pytest.raises(ReplayVerificationError, match="proposal hash|approval phrase|decision hash"):
        ledger.verify_report_file(report_path)


def test_decision_ledger_is_idempotent_for_same_decision(tmp_path):
    ledger = DecisionLedger(tmp_path / "decision_ledger.json")
    report = report_with_proposal()

    first = ledger.record_report(report)
    second = ledger.record_report(report)

    assert first == second
    assert len(json.loads((tmp_path / "decision_ledger.json").read_text())) == 1


def test_decision_ledger_rejects_same_run_fingerprint_with_changed_decision(tmp_path):
    ledger = DecisionLedger(tmp_path / "decision_ledger.json")
    report = report_with_proposal()
    ledger.record_report(report)
    report.proposals[0].dollar_amount = 55.0
    report.execution_approval_phrase = ExecutionGate().expected_approval_phrase(
        report.proposals,
        run_fingerprint=report.audit["run_fingerprint"],
    )

    with pytest.raises(ReplayVerificationError, match="changed decision"):
        ledger.record_report(report)


def test_decision_ledger_detects_report_tampering_on_replay(tmp_path):
    ledger = DecisionLedger(tmp_path / "decision_ledger.json")
    report = report_with_proposal()
    ledger.record_report(report)
    report.execution_approval_phrase = "Approve exact orders: BUY $50.00 MSFT"

    with pytest.raises(ReplayVerificationError, match="approval phrase"):
        ledger.verify_report(report)


def test_decision_ledger_detects_chain_tampering(tmp_path):
    ledger_path = tmp_path / "decision_ledger.json"
    ledger = DecisionLedger(ledger_path)
    first = report_with_proposal()
    second = report_with_proposal()
    second.audit["run_fingerprint"] = "ffff23def4567890"
    second.execution_approval_phrase = ExecutionGate().expected_approval_phrase(
        second.proposals,
        run_fingerprint="ffff23def4567890",
    )

    ledger.record_report(first)
    ledger.record_report(second)
    entries = json.loads(ledger_path.read_text())
    entries[0]["decision_hash"] = "tampered"
    ledger_path.write_text(json.dumps(entries, indent=2), encoding="utf-8")

    with pytest.raises(ReplayVerificationError, match="chain"):
        ledger.verify_chain()
