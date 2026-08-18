from stock_lab.models import CandidateScore, PortfolioSnapshot, ProposedOrder, ResearchReport, RunConfig
from stock_lab.report import render_markdown_report


def test_markdown_report_contains_approval_gate_and_risk_caps():
    report = ResearchReport(
        config=RunConfig(first_week_budget=200.0),
        portfolio=PortfolioSnapshot(account_value=1010, buying_power=1010, cash=1010),
        candidates=[
            CandidateScore(
                symbol="NVDA",
                score=88,
                momentum=90,
                catalyst=80,
                quality=70,
                technical=90,
                regime_fit=70,
                risk_liquidity=75,
                thesis="thesis",
                invalidation="invalidation",
                exit_plan="exit",
            )
        ],
        proposals=[
            ProposedOrder(
                symbol="NVDA",
                side="buy",
                dollar_amount=60,
                order_type="market",
                thesis="thesis",
                invalidation="invalidation",
                exit_plan="exit",
                score=88,
            )
        ],
        execution_approval_phrase="Approve exact orders: BUY $60.00 NVDA",
        notes=["Dry-run only"],
    )

    text = render_markdown_report(report)

    assert "Not financial advice" in text
    assert "First-week live deployment cap: $200.00" in text
    assert "Approve exact orders: BUY $60.00 NVDA" in text

