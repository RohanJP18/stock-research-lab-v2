from stock_lab.account_risk import AccountRiskGuard
from stock_lab.final_risk_gate import FinalRiskGate
from stock_lab.models import ProposedOrder
from stock_lab.trade_journal import TradeJournal


def order(symbol="TQQQ", amount=50.0):
    return ProposedOrder(
        symbol=symbol,
        side="buy",
        dollar_amount=amount,
        order_type="market",
        thesis="thesis",
        invalidation="invalidation",
        exit_plan="exit",
        score=80.0,
    )


def test_account_risk_guard_flags_consecutive_losses():
    journal = TradeJournal(
        [
            _trade("TQQQ", "2026-08-01", 100, 96),
            _trade("SOXL", "2026-08-02", 50, 47),
            _trade("UPRO", "2026-08-03", 75, 72),
        ]
    )

    risk = AccountRiskGuard(max_consecutive_losses=3).evaluate(journal, account_value=1000.0)

    assert "account:consecutive_losses_gte_3" in risk["risk_flags"]
    assert risk["trading_allowed"] is False


def test_account_risk_guard_flags_realized_drawdown_against_account_value():
    journal = TradeJournal(
        [
            _trade("TQQQ", "2026-08-01", 100, 115, amount=100),
            _trade("SOXL", "2026-08-02", 50, 40, amount=150),
            _trade("UPRO", "2026-08-03", 75, 66, amount=100),
        ]
    )

    risk = AccountRiskGuard(max_realized_drawdown_pct=0.02).evaluate(journal, account_value=1000.0)

    assert risk["max_realized_drawdown_pct"] <= -0.02
    assert "account:realized_drawdown_gt_2pct" in risk["risk_flags"]


def test_account_risk_guard_flags_same_day_realized_loss():
    journal = TradeJournal(
        [
            _trade("TQQQ", "2026-08-20", 100, 93, amount=100),
            _trade("SOXL", "2026-08-20", 50, 48, amount=100),
        ]
    )

    risk = AccountRiskGuard(max_daily_realized_loss_pct=0.008).evaluate(
        journal,
        account_value=1000.0,
        as_of_date="2026-08-20",
    )

    assert risk["as_of_realized_pnl"] < -8.0
    assert "account:daily_realized_loss_gt_0.8pct" in risk["risk_flags"]


def test_final_risk_gate_blocks_account_kill_switch_flags():
    proposals = [order()]
    risk_summary = {"risk_flags": ["account:consecutive_losses_gte_3"]}

    decision = FinalRiskGate().apply(proposals, risk_summary)

    assert decision.status == "blocked"
    assert decision.accepted == []
    assert decision.blocked == proposals


def _trade(symbol, exit_date, entry_price, exit_price, amount=100.0):
    return {
        "symbol": symbol,
        "side": "buy",
        "entry_date": "2026-08-01",
        "exit_date": exit_date,
        "entry_price": entry_price,
        "exit_price": exit_price,
        "dollar_amount": amount,
        "strategy": "leveraged_tactical",
        "validation_status": "pass",
    }
