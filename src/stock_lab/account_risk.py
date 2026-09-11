from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any

from stock_lab.trade_journal import TradeJournal


@dataclass
class AccountRiskGuard:
    max_consecutive_losses: int = 3
    max_realized_drawdown_pct: float = 0.02
    max_daily_realized_loss_pct: float = 0.008

    def evaluate(
        self,
        journal: TradeJournal,
        account_value: float,
        as_of_date: str | None = None,
    ) -> dict[str, Any]:
        if account_value <= 0:
            raise ValueError("account_value must be positive for account risk evaluation")

        rows = [journal._normalize(entry) for entry in journal.entries]
        if not rows:
            return self._empty()

        rows = sorted(rows, key=lambda row: (row["exit_date"], row["symbol"]))
        pnls = [float(row["realized_pnl"]) for row in rows]
        consecutive_losses = self._consecutive_losses(pnls)
        max_drawdown = self._max_drawdown(pnls)
        max_drawdown_pct = max_drawdown / account_value
        as_of = as_of_date or str(date.today())
        as_of_realized_pnl = round(sum(float(row["realized_pnl"]) for row in rows if row["exit_date"] == as_of), 2)
        as_of_realized_pnl_pct = as_of_realized_pnl / account_value

        flags: list[str] = []
        if consecutive_losses >= self.max_consecutive_losses:
            flags.append(f"account:consecutive_losses_gte_{self.max_consecutive_losses}")
        if max_drawdown_pct <= -abs(self.max_realized_drawdown_pct):
            flags.append(f"account:realized_drawdown_gt_{self._pct_label(self.max_realized_drawdown_pct)}")
        if as_of_realized_pnl_pct <= -abs(self.max_daily_realized_loss_pct):
            flags.append(f"account:daily_realized_loss_gt_{self._pct_label(self.max_daily_realized_loss_pct)}")

        return {
            "trading_allowed": not flags,
            "risk_flags": flags,
            "closed_trades": len(rows),
            "consecutive_losses": consecutive_losses,
            "max_realized_drawdown": round(max_drawdown, 2),
            "max_realized_drawdown_pct": round(max_drawdown_pct, 4),
            "as_of_date": as_of,
            "as_of_realized_pnl": as_of_realized_pnl,
            "as_of_realized_pnl_pct": round(as_of_realized_pnl_pct, 4),
        }

    def _empty(self) -> dict[str, Any]:
        return {
            "trading_allowed": True,
            "risk_flags": [],
            "closed_trades": 0,
            "consecutive_losses": 0,
            "max_realized_drawdown": 0.0,
            "max_realized_drawdown_pct": 0.0,
            "as_of_date": "",
            "as_of_realized_pnl": 0.0,
            "as_of_realized_pnl_pct": 0.0,
        }

    def _consecutive_losses(self, pnls: list[float]) -> int:
        count = 0
        for pnl in reversed(pnls):
            if pnl < 0:
                count += 1
            else:
                break
        return count

    def _max_drawdown(self, pnls: list[float]) -> float:
        equity = 0.0
        peak = 0.0
        max_drawdown = 0.0
        for pnl in pnls:
            equity += pnl
            peak = max(peak, equity)
            max_drawdown = min(max_drawdown, equity - peak)
        return max_drawdown

    def _pct_label(self, value: float) -> str:
        pct = abs(value) * 100.0
        return f"{pct:g}pct"
