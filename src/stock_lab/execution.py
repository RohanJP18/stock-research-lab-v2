from __future__ import annotations

from dataclasses import asdict
import uuid
from typing import Iterable, Optional

from stock_lab.models import ProposedOrder


class ApprovalRequired(PermissionError):
    pass


class DuplicateOrder(PermissionError):
    pass


class ExecutionGate:
    def expected_approval_phrase(self, orders: Iterable[ProposedOrder]) -> str:
        fragments = [order.approval_fragment() for order in orders]
        return "Approve exact orders: " + "; ".join(fragments)

    def prepare_real_order(
        self,
        order: ProposedOrder,
        approval_text: Optional[str] = None,
        full_slate: Optional[Iterable[ProposedOrder]] = None,
        seen_proposal_hashes: Optional[set[str]] = None,
    ) -> dict:
        slate = list(full_slate) if full_slate is not None else [order]
        expected = self.expected_approval_phrase(slate)
        if approval_text != expected:
            raise ApprovalRequired(f"Real order requires exact approval phrase: {expected}")
        proposal_hash = order.proposal_hash()
        if seen_proposal_hashes and proposal_hash in seen_proposal_hashes:
            raise DuplicateOrder(f"Duplicate logical order blocked: {proposal_hash}")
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
            "audit": asdict(order),
        }
