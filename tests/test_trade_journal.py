import json

import pytest

from stock_lab.trade_journal import TradeJournal, TradeJournalError


def test_trade_journal_summarizes_closed_trade_outcomes():
    journal = TradeJournal(
        [
            {
                "symbol": "TQQQ",
                "side": "buy",
                "entry_date": "2026-08-01",
                "exit_date": "2026-08-04",
                "entry_price": 100.0,
                "exit_price": 108.0,
                "dollar_amount": 50.0,
                "fees": 0.05,
                "strategy": "leveraged_tactical",
                "validation_status": "pass",
            },
            {
                "symbol": "SOXL",
                "side": "buy",
                "entry_date": "2026-08-05",
                "exit_date": "2026-08-07",
                "entry_price": 40.0,
                "exit_price": 38.0,
                "dollar_amount": 40.0,
                "fees": 0.04,
                "strategy": "leveraged_tactical",
                "validation_status": "watch",
            },
        ]
    )

    summary = journal.summary()

    assert summary["closed_trades"] == 2
    assert summary["win_rate"] == 0.5
    assert summary["total_realized_pnl"] == pytest.approx(1.91)
    assert summary["average_return"] == pytest.approx(0.014)
    assert summary["profit_factor"] == pytest.approx(1.9363)
    assert summary["max_drawdown"] <= 0
    assert summary["by_strategy"]["leveraged_tactical"]["closed_trades"] == 2


def test_trade_journal_rejects_open_or_incomplete_trade_for_closed_summary():
    journal = TradeJournal(
        [
            {
                "symbol": "TQQQ",
                "side": "buy",
                "entry_date": "2026-08-01",
                "entry_price": 100.0,
                "dollar_amount": 50.0,
            }
        ]
    )

    with pytest.raises(TradeJournalError, match="exit"):
        journal.summary()


def test_trade_journal_loads_json_file(tmp_path):
    path = tmp_path / "journal.json"
    path.write_text(
        json.dumps(
            [
                {
                    "symbol": "WEBL",
                    "side": "buy",
                    "entry_date": "2026-08-01",
                    "exit_date": "2026-08-03",
                    "entry_price": 20.0,
                    "exit_price": 21.0,
                    "dollar_amount": 25.0,
                    "strategy": "leveraged_tactical",
                }
            ]
        ),
        encoding="utf-8",
    )

    summary = TradeJournal.from_json(path).summary()

    assert summary["closed_trades"] == 1
    assert summary["total_realized_pnl"] == 1.25
