from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

from stock_lab.audit import stable_fingerprint
from stock_lab.execution import ExecutionGate
from stock_lab.models import ResearchReport


class ReplayVerificationError(ValueError):
    pass


def report_decision_hash(report: ResearchReport) -> str:
    return stable_fingerprint(_stable_report_payload(report), length=64)


def report_payload_decision_hash(payload: dict[str, object]) -> str:
    return stable_fingerprint(_stable_report_payload_dict(payload), length=64)


class DecisionLedger:
    def __init__(self, path: Path):
        self.path = path

    def record_report(self, report: ResearchReport, run_label: str = "") -> dict[str, object]:
        self._validate_replay_invariants(report)
        entries = self._load()
        decision_hash = report_decision_hash(report)
        run_fingerprint = str(report.audit.get("run_fingerprint", ""))
        existing = [entry for entry in entries if entry.get("run_fingerprint") == run_fingerprint]
        for entry in existing:
            if entry.get("decision_hash") == decision_hash:
                return entry
        if existing:
            raise ReplayVerificationError(
                f"Run fingerprint {run_fingerprint} already exists with a changed decision package"
            )

        previous_record_hash = str(entries[-1]["record_hash"]) if entries else ""
        entry = {
            "recorded_at": datetime.now(timezone.utc).isoformat(),
            "run_label": run_label,
            "run_fingerprint": run_fingerprint,
            "config_fingerprint": str(report.audit.get("config_fingerprint", "")),
            "data_fingerprint": str(report.audit.get("data_fingerprint", "")),
            "engine": str(report.audit.get("engine", "")),
            "allocation_model": str(report.audit.get("allocation_model", "")),
            "risk_gate_status": str(report.risk_gate.get("status", "")),
            "proposal_hashes": [order.proposal_hash() for order in report.proposals],
            "approval_phrase": report.execution_approval_phrase,
            "decision_hash": decision_hash,
            "previous_record_hash": previous_record_hash,
        }
        entry["record_hash"] = _record_hash(entry)
        entries.append(entry)
        self._write(entries)
        return entry

    def verify_report(self, report: ResearchReport) -> dict[str, object]:
        self._validate_replay_invariants(report)
        self.verify_chain()
        run_fingerprint = str(report.audit.get("run_fingerprint", ""))
        decision_hash = report_decision_hash(report)
        entries = [
            entry
            for entry in self._load()
            if entry.get("run_fingerprint") == run_fingerprint
        ]
        if not entries:
            raise ReplayVerificationError(f"No decision ledger entry for run {run_fingerprint}")
        entry = entries[-1]
        if entry.get("decision_hash") != decision_hash:
            raise ReplayVerificationError(f"Report for run {run_fingerprint} does not match ledger decision hash")
        expected_proposal_hashes = [order.proposal_hash() for order in report.proposals]
        if entry.get("proposal_hashes") != expected_proposal_hashes:
            raise ReplayVerificationError("Report proposal hashes do not match decision ledger")
        if entry.get("approval_phrase") != report.execution_approval_phrase:
            raise ReplayVerificationError("Report approval phrase does not match decision ledger")
        return entry

    def verify_report_file(self, report_path: Path) -> dict[str, object]:
        payload = json.loads(report_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ReplayVerificationError(f"Report file must contain a JSON object: {report_path}")
        self._validate_payload_replay_invariants(payload)
        self.verify_chain()
        audit = payload.get("audit", {})
        run_fingerprint = str(audit.get("run_fingerprint", "")) if isinstance(audit, dict) else ""
        decision_hash = report_payload_decision_hash(payload)
        entries = [
            entry
            for entry in self._load()
            if entry.get("run_fingerprint") == run_fingerprint
        ]
        if not entries:
            raise ReplayVerificationError(f"No decision ledger entry for run {run_fingerprint}")
        entry = entries[-1]
        if entry.get("decision_hash") != decision_hash:
            raise ReplayVerificationError(f"Report file for run {run_fingerprint} does not match ledger decision hash")
        expected_proposal_hashes = [
            str(proposal.get("proposal_hash", ""))
            for proposal in payload.get("proposals", [])
            if isinstance(proposal, dict)
        ]
        if entry.get("proposal_hashes") != expected_proposal_hashes:
            raise ReplayVerificationError("Report file proposal hashes do not match decision ledger")
        if entry.get("approval_phrase") != payload.get("execution_approval_phrase"):
            raise ReplayVerificationError("Report file approval phrase does not match decision ledger")
        return entry

    def verify_chain(self) -> None:
        previous = ""
        for idx, entry in enumerate(self._load()):
            if entry.get("previous_record_hash", "") != previous:
                raise ReplayVerificationError(f"Decision ledger chain broken at entry {idx}")
            recorded_hash = str(entry.get("record_hash", ""))
            if _record_hash(entry) != recorded_hash:
                raise ReplayVerificationError(f"Decision ledger chain hash mismatch at entry {idx}")
            previous = recorded_hash

    def _load(self) -> list[dict[str, object]]:
        if not self.path.exists():
            return []
        raw = self.path.read_text(encoding="utf-8").strip()
        if not raw:
            return []
        data = json.loads(raw)
        if not isinstance(data, list):
            raise ReplayVerificationError(f"Decision ledger must be a JSON list: {self.path}")
        return data

    def _write(self, entries: list[dict[str, object]]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(entries, indent=2), encoding="utf-8")

    def _validate_replay_invariants(self, report: ResearchReport) -> None:
        run_fingerprint = str(report.audit.get("run_fingerprint", ""))
        if len(run_fingerprint) != 16:
            raise ReplayVerificationError("Report is missing a valid run fingerprint")
        expected = (
            ExecutionGate().expected_approval_phrase(report.proposals, run_fingerprint=run_fingerprint)
            if report.proposals
            else "No orders proposed"
        )
        if report.execution_approval_phrase != expected:
            raise ReplayVerificationError("Report approval phrase is not replay-valid for its proposals")

    def _validate_payload_replay_invariants(self, payload: dict[str, object]) -> None:
        audit = payload.get("audit", {})
        run_fingerprint = str(audit.get("run_fingerprint", "")) if isinstance(audit, dict) else ""
        if len(run_fingerprint) != 16:
            raise ReplayVerificationError("Report file is missing a valid run fingerprint")
        proposals = payload.get("proposals", [])
        if not isinstance(proposals, list):
            raise ReplayVerificationError("Report file proposals must be a list")
        approval_phrase = str(payload.get("execution_approval_phrase", ""))
        expected_fragments = []
        for proposal in proposals:
            if not isinstance(proposal, dict):
                raise ReplayVerificationError("Report file proposal entries must be objects")
            side = str(proposal.get("side", "")).upper()
            amount = float(proposal.get("dollar_amount", 0.0))
            symbol = str(proposal.get("symbol", ""))
            expected_fragments.append(f"{side} ${amount:.2f} {symbol}")
            proposal_hash = str(proposal.get("proposal_hash", ""))
            if len(proposal_hash) != 64:
                raise ReplayVerificationError("Report file proposal missing valid proposal hash")
            if proposal_hash != _proposal_hash_from_payload(proposal):
                raise ReplayVerificationError("Report file proposal hash does not match proposal fields")
        expected = (
            "Approve exact orders: " + "; ".join([f"RUN {run_fingerprint}"] + expected_fragments)
            if proposals
            else "No orders proposed"
        )
        if approval_phrase != expected:
            raise ReplayVerificationError("Report file approval phrase is not replay-valid for its proposals")


def _stable_report_payload(report: ResearchReport) -> dict[str, object]:
    payload = report.to_dict()
    return _stable_report_payload_dict(payload)


def _stable_report_payload_dict(payload: dict[str, object]) -> dict[str, object]:
    payload = deepcopy(payload)
    if isinstance(payload.get("config"), dict):
        payload["config"].pop("created_at", None)
    if isinstance(payload.get("audit"), dict):
        payload["audit"].pop("generated_at", None)
    return payload


def _record_hash(entry: dict[str, object]) -> str:
    payload = {key: value for key, value in entry.items() if key != "record_hash"}
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _proposal_hash_from_payload(proposal: dict[str, object]) -> str:
    payload = {
        "symbol": str(proposal.get("symbol", "")),
        "side": str(proposal.get("side", "")),
        "dollar_amount": round(float(proposal.get("dollar_amount", 0.0)), 2),
        "order_type": str(proposal.get("order_type", "")),
        "time_in_force": str(proposal.get("time_in_force", "")),
        "market_hours": str(proposal.get("market_hours", "")),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()
