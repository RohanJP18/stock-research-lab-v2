from __future__ import annotations

from dataclasses import dataclass, field

from stock_lab.models import ProposedOrder


@dataclass
class FinalRiskDecision:
    status: str
    accepted: list[ProposedOrder]
    blocked: list[ProposedOrder]
    risk_flags: list[str] = field(default_factory=list)
    blocking_flags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        return {
            "status": self.status,
            "accepted_count": len(self.accepted),
            "blocked_count": len(self.blocked),
            "risk_flags": self.risk_flags,
            "blocking_flags": self.blocking_flags,
        }


class FinalRiskGate:
    def __init__(self, hard_block_flags: set[str] | None = None):
        self.hard_block_flags = hard_block_flags or {
            "deployment:gt_25pct_account",
            "stress:worst_case_gt_3pct_account",
            "sector:combined_gt_40pct_account",
            "correlation:combined_gt_50pct_account",
            "account:consecutive_losses_gte_3",
            "account:realized_drawdown_gt_2pct",
            "account:daily_realized_loss_gt_0.8pct",
        }

    def apply(
        self,
        proposals: list[ProposedOrder],
        risk_summary: dict[str, object],
    ) -> FinalRiskDecision:
        flags = [str(flag) for flag in risk_summary.get("risk_flags", [])]
        if not proposals:
            return FinalRiskDecision(
                status="no_orders",
                accepted=[],
                blocked=[],
                risk_flags=flags,
                blocking_flags=[],
            )

        blocking_flags = [flag for flag in flags if flag in self.hard_block_flags]
        if blocking_flags:
            return FinalRiskDecision(
                status="blocked",
                accepted=[],
                blocked=proposals,
                risk_flags=flags,
                blocking_flags=blocking_flags,
            )

        status = "passed_with_warnings" if flags else "passed"
        return FinalRiskDecision(
            status=status,
            accepted=proposals,
            blocked=[],
            risk_flags=flags,
            blocking_flags=[],
        )
