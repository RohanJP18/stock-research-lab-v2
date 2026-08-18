from __future__ import annotations

from stock_lab.models import ResearchReport


def render_markdown_report(report: ResearchReport) -> str:
    lines = [
        "Not financial advice; research brief for manual decision.",
        "",
        "# Stock Research Lab V2 Dry Run",
        "",
        "## Portfolio Snapshot",
        f"- Account: {report.portfolio.account_mask}",
        f"- Account value: ${report.portfolio.account_value:,.2f}",
        f"- Buying power: ${report.portfolio.buying_power:,.2f}",
        f"- Cash: ${report.portfolio.cash:,.2f}",
        f"- First-week live deployment cap: ${report.config.first_week_budget:,.2f}",
        f"- Cash reserve target: {report.config.cash_reserve_pct:.0%}",
        "",
        "## Market Regime",
        f"- Regime: {report.market_regime.label if report.market_regime else 'unknown'}",
        f"- Regime deployment cap: ${report.market_regime.max_deployment:,.2f}" if report.market_regime else "- Regime deployment cap: unknown",
        f"- Reason: {report.market_regime.reason}" if report.market_regime else "- Reason: unavailable",
        "",
        "## Top Candidates",
    ]

    for idx, candidate in enumerate(report.candidates[:10], start=1):
        backtest = ""
        if candidate.backtest_return is not None:
            backtest = (
                f" | 60d return {candidate.backtest_return:.2%}, "
                f"max drawdown {candidate.backtest_max_drawdown:.2%}"
            )
        lines.append(
            f"{idx}. {candidate.symbol}: score {candidate.score:.1f} "
            f"(momentum {candidate.momentum:.1f}, catalyst {candidate.catalyst:.1f}, "
            f"quality {candidate.quality:.1f}){backtest}"
        )

    lines.extend(["", "## Proposed Order Slate"])
    if report.proposals:
        for order in report.proposals:
            lines.extend(
                [
                    f"- {order.side.upper()} ${order.dollar_amount:.2f} {order.symbol} "
                    f"({order.order_type}, {order.market_hours})",
                    f"  Thesis: {order.thesis}",
                    f"  Invalidation: {order.invalidation}",
                    f"  Exit plan: {order.exit_plan}",
                    f"  Proposal hash: {order.proposal_hash()}",
                ]
            )
    else:
        lines.append("- No orders proposed.")

    lines.extend(
        [
            "",
            "## Approval Gate",
            report.execution_approval_phrase,
            "",
            "## Notes",
        ]
    )
    lines.extend(f"- {note}" for note in report.notes)
    lines.append("")
    return "\n".join(lines)
