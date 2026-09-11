from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class TradeJournalError(ValueError):
    pass


class TradeJournal:
    def __init__(self, entries: list[dict[str, Any]]):
        self.entries = entries

    @classmethod
    def from_json(cls, path: Path) -> "TradeJournal":
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            raise TradeJournalError("Trade journal must be a JSON list")
        return cls(data)

    def summary(self) -> dict[str, Any]:
        rows = [self._normalize(entry) for entry in self.entries]
        if not rows:
            return self._empty_summary()

        returns = [row["return_pct"] for row in rows]
        pnls = [row["realized_pnl"] for row in rows]
        wins = [pnl for pnl in pnls if pnl > 0]
        losses = [pnl for pnl in pnls if pnl < 0]
        equity_curve = self._equity_curve(pnls)

        return {
            "closed_trades": len(rows),
            "win_rate": round(len(wins) / len(rows), 4),
            "total_realized_pnl": round(sum(pnls), 2),
            "average_return": round(sum(returns) / len(returns), 4),
            "median_return": round(sorted(returns)[len(returns) // 2], 4),
            "profit_factor": round(sum(wins) / abs(sum(losses)), 4) if losses else 999.0,
            "max_drawdown": round(self._max_drawdown(equity_curve), 4),
            "average_hold_days": round(sum(row["hold_days"] for row in rows) / len(rows), 2),
            "by_strategy": self._group_summary(rows, "strategy"),
            "by_validation_status": self._group_summary(rows, "validation_status"),
        }

    def _normalize(self, entry: dict[str, Any]) -> dict[str, Any]:
        required = ["symbol", "side", "entry_date", "exit_date", "entry_price", "exit_price", "dollar_amount"]
        missing = [field for field in required if field not in entry or entry[field] in {None, ""}]
        if missing:
            raise TradeJournalError(f"Closed trade missing required exit data: {missing}")

        side = str(entry["side"]).lower()
        if side != "buy":
            raise TradeJournalError("Only long buy trade journal entries are supported")

        entry_price = float(entry["entry_price"])
        exit_price = float(entry["exit_price"])
        dollar_amount = float(entry["dollar_amount"])
        fees = float(entry.get("fees", 0.0))
        if entry_price <= 0 or exit_price <= 0 or dollar_amount <= 0:
            raise TradeJournalError("Trade prices and dollar amount must be positive")

        gross_return_pct = exit_price / entry_price - 1.0
        realized_pnl = dollar_amount * gross_return_pct - fees
        net_return_pct = realized_pnl / dollar_amount
        return {
            "symbol": str(entry["symbol"]).upper(),
            "strategy": str(entry.get("strategy", "unknown")),
            "validation_status": str(entry.get("validation_status", "unknown")),
            "entry_date": str(entry["entry_date"]),
            "exit_date": str(entry["exit_date"]),
            "return_pct": net_return_pct,
            "realized_pnl": realized_pnl,
            "hold_days": self._hold_days(str(entry["entry_date"]), str(entry["exit_date"])),
        }

    def _group_summary(self, rows: list[dict[str, Any]], field: str) -> dict[str, dict[str, float]]:
        groups: dict[str, list[dict[str, Any]]] = {}
        for row in rows:
            groups.setdefault(str(row[field]), []).append(row)
        summary = {}
        for key, group in groups.items():
            pnls = [row["realized_pnl"] for row in group]
            returns = [row["return_pct"] for row in group]
            wins = [pnl for pnl in pnls if pnl > 0]
            summary[key] = {
                "closed_trades": len(group),
                "win_rate": round(len(wins) / len(group), 4),
                "total_realized_pnl": round(sum(pnls), 2),
                "average_return": round(sum(returns) / len(returns), 4),
            }
        return summary

    def _equity_curve(self, pnls: list[float]) -> list[float]:
        equity = [0.0]
        for pnl in pnls:
            equity.append(equity[-1] + pnl)
        return equity

    def _max_drawdown(self, equity_curve: list[float]) -> float:
        peak = equity_curve[0]
        max_drawdown = 0.0
        for value in equity_curve:
            peak = max(peak, value)
            drawdown = value - peak
            max_drawdown = min(max_drawdown, drawdown)
        return max_drawdown

    def _hold_days(self, entry_date: str, exit_date: str) -> int:
        from datetime import date

        start = date.fromisoformat(entry_date)
        end = date.fromisoformat(exit_date)
        if end < start:
            raise TradeJournalError("Exit date cannot be before entry date")
        return (end - start).days

    def _empty_summary(self) -> dict[str, Any]:
        return {
            "closed_trades": 0,
            "win_rate": 0.0,
            "total_realized_pnl": 0.0,
            "average_return": 0.0,
            "median_return": 0.0,
            "profit_factor": 0.0,
            "max_drawdown": 0.0,
            "average_hold_days": 0.0,
            "by_strategy": {},
            "by_validation_status": {},
        }
