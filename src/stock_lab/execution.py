from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import uuid
from typing import Iterable, Mapping, Optional

from stock_lab.models import ProposedOrder


class ApprovalRequired(PermissionError):
    pass


class DuplicateOrder(PermissionError):
    pass


class PreflightRejected(PermissionError):
    pass


@dataclass
class BrokerReview:
    symbol: str
    reviewed_price: float
    current_price: float
    reviewed_at: str
    current_time: str
    review_id: str = ""

    def age_seconds(self) -> float:
        reviewed = datetime.fromisoformat(self.reviewed_at)
        current = datetime.fromisoformat(self.current_time)
        return (current - reviewed).total_seconds()

    def price_drift_pct(self) -> float:
        if self.reviewed_price <= 0:
            raise PreflightRejected("Broker review price must be positive")
        return round((self.current_price / self.reviewed_price) - 1.0, 6)

    def to_dict(self) -> dict[str, object]:
        return {
            "symbol": self.symbol,
            "reviewed_price": self.reviewed_price,
            "current_price": self.current_price,
            "reviewed_at": self.reviewed_at,
            "current_time": self.current_time,
            "review_id": self.review_id,
            "age_seconds": self.age_seconds(),
            "price_drift_pct": self.price_drift_pct(),
        }


class ExecutionGate:
    def __init__(
        self,
        max_review_age_seconds: int = 90,
        max_price_drift_pct: float = 0.015,
        require_broker_review: bool = False,
        require_decision_record: bool = False,
    ):
        self.max_review_age_seconds = max_review_age_seconds
        self.max_price_drift_pct = max_price_drift_pct
        self.require_broker_review = require_broker_review
        self.require_decision_record = require_decision_record

    def expected_approval_phrase(
        self,
        orders: Iterable[ProposedOrder],
        run_fingerprint: Optional[str] = None,
    ) -> str:
        fragments = [order.approval_fragment() for order in orders]
        if run_fingerprint:
            fragments = [f"RUN {run_fingerprint}"] + fragments
        return "Approve exact orders: " + "; ".join(fragments)

    def prepare_real_order(
        self,
        order: ProposedOrder,
        approval_text: Optional[str] = None,
        full_slate: Optional[Iterable[ProposedOrder]] = None,
        seen_proposal_hashes: Optional[set[str]] = None,
        broker_review: Optional[BrokerReview] = None,
        run_fingerprint: Optional[str] = None,
        decision_record: Optional[Mapping[str, object]] = None,
    ) -> dict:
        slate = list(full_slate) if full_slate is not None else [order]
        expected = self.expected_approval_phrase(slate, run_fingerprint=run_fingerprint)
        if approval_text != expected:
            raise ApprovalRequired(f"Real order requires exact approval phrase: {expected}")
        proposal_hash = order.proposal_hash()
        if seen_proposal_hashes and proposal_hash in seen_proposal_hashes:
            raise DuplicateOrder(f"Duplicate logical order blocked: {proposal_hash}")
        decision_payload = self._validate_decision_record(
            order,
            slate,
            expected,
            run_fingerprint,
            decision_record,
        )
        broker_review_payload = self._validate_broker_review(order, broker_review)
        ref_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"stock-lab-v2:{proposal_hash}"))
        return {
            "symbol": order.symbol,
            "side": order.side,
            "dollar_amount": f"{order.dollar_amount:.2f}",
            "type": order.order_type,
            "time_in_force": order.time_in_force,
            "market_hours": order.market_hours,
            "proposal_hash": proposal_hash,
            "ref_id": ref_id,
            "run_fingerprint": run_fingerprint or "",
            "decision_hash": decision_payload.get("decision_hash", ""),
            "decision_record": decision_payload,
            "broker_review": broker_review_payload,
            "audit": asdict(order),
        }

    def _validate_decision_record(
        self,
        order: ProposedOrder,
        slate: list[ProposedOrder],
        expected_approval: str,
        run_fingerprint: Optional[str],
        decision_record: Optional[Mapping[str, object]],
    ) -> dict[str, object]:
        if decision_record is None:
            if self.require_decision_record:
                raise PreflightRejected("Decision ledger record is required before real order preparation")
            return {}

        record_run = str(decision_record.get("run_fingerprint", ""))
        if record_run != (run_fingerprint or ""):
            raise PreflightRejected(
                f"Decision ledger run fingerprint mismatch: expected {run_fingerprint or ''}, got {record_run}"
            )
        record_approval = str(decision_record.get("approval_phrase", ""))
        if record_approval != expected_approval:
            raise PreflightRejected("Decision ledger approval phrase mismatch")
        record_hashes = [str(item) for item in decision_record.get("proposal_hashes", [])]
        expected_hashes = [slate_order.proposal_hash() for slate_order in slate]
        if record_hashes != expected_hashes:
            raise PreflightRejected("Decision ledger proposal slate mismatch")
        if order.proposal_hash() not in record_hashes:
            raise PreflightRejected(f"Decision ledger does not include proposal for {order.symbol}")
        risk_status = str(decision_record.get("risk_gate_status", ""))
        if risk_status not in {"passed", "passed_with_warnings"}:
            raise PreflightRejected(f"Decision ledger risk gate status is not executable: {risk_status or 'missing'}")
        decision_hash = str(decision_record.get("decision_hash", ""))
        record_hash = str(decision_record.get("record_hash", ""))
        if len(decision_hash) != 64 or len(record_hash) != 64:
            raise PreflightRejected("Decision ledger record is missing stable hashes")
        return {
            "run_fingerprint": record_run,
            "decision_hash": decision_hash,
            "record_hash": record_hash,
            "risk_gate_status": risk_status,
        }

    def _validate_broker_review(
        self,
        order: ProposedOrder,
        broker_review: Optional[BrokerReview],
    ) -> dict[str, object]:
        if broker_review is None:
            if self.require_broker_review:
                raise PreflightRejected("Broker review is required before real order preparation")
            return {}
        if broker_review.symbol.upper() != order.symbol.upper():
            raise PreflightRejected(
                f"Broker review symbol mismatch: expected {order.symbol}, got {broker_review.symbol}"
            )
        if broker_review.age_seconds() < 0:
            raise PreflightRejected("Broker review current_time cannot be before reviewed_at")
        if broker_review.age_seconds() > self.max_review_age_seconds:
            raise PreflightRejected(
                f"Broker review is stale: {broker_review.age_seconds():.0f}s old"
            )
        drift = abs(broker_review.price_drift_pct())
        if drift > self.max_price_drift_pct:
            raise PreflightRejected(
                f"Broker review price drift {drift:.2%} exceeds {self.max_price_drift_pct:.2%}"
            )
        return broker_review.to_dict()


class ExecutionLedger:
    def __init__(self, path: Path):
        self.path = path

    def seen_proposal_hashes(self) -> set[str]:
        return {
            str(entry["proposal_hash"])
            for entry in self._load()
            if entry.get("proposal_hash")
        }

    def record(self, prepared_order: dict, run_id: str) -> None:
        entries = self._load()
        proposal_hash = str(prepared_order["proposal_hash"])
        if any(entry.get("proposal_hash") == proposal_hash for entry in entries):
            raise DuplicateOrder(f"Duplicate logical order blocked: {proposal_hash}")
        entries.append(
            {
                "recorded_at": datetime.now(timezone.utc).isoformat(),
                "run_id": run_id,
                "run_fingerprint": prepared_order.get("run_fingerprint", ""),
                "proposal_hash": proposal_hash,
                "ref_id": prepared_order["ref_id"],
                "symbol": prepared_order["symbol"],
                "side": prepared_order["side"],
                "dollar_amount": prepared_order["dollar_amount"],
                "order_type": prepared_order["type"],
                "market_hours": prepared_order["market_hours"],
                "broker_review": prepared_order.get("broker_review", {}),
            }
        )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(entries, indent=2), encoding="utf-8")

    def _load(self) -> list[dict]:
        if not self.path.exists():
            return []
        raw = self.path.read_text(encoding="utf-8").strip()
        if not raw:
            return []
        data = json.loads(raw)
        if not isinstance(data, list):
            raise ValueError(f"Execution ledger must be a JSON list: {self.path}")
        return data
