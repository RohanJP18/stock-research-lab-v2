from __future__ import annotations

from stock_lab.models import ResearchReport


def _money(value: float) -> str:
    prefix = "-" if value < 0 else ""
    return f"{prefix}${abs(value):,.2f}"


def _largest_exposure(exposures: object) -> str:
    if not isinstance(exposures, dict) or not exposures:
        return "none"
    key, value = max(exposures.items(), key=lambda item: float(item[1]))
    return f"{key} ${float(value):,.2f}"


def _format_backtest_analytics(analytics: dict[str, object]) -> str:
    if not analytics:
        return ""
    return (
        f", Sharpe {float(analytics.get('sharpe_ratio', 0.0)):.2f}, "
        f"Sortino {float(analytics.get('sortino_ratio', 0.0)):.2f}, "
        f"Calmar {float(analytics.get('calmar_ratio', 0.0)):.2f}, "
        f"VaR95 {float(analytics.get('value_at_risk_95', 0.0)):.2%}, "
        f"CVaR95 {float(analytics.get('conditional_value_at_risk_95', 0.0)):.2%}"
    )


def render_markdown_report(report: ResearchReport) -> str:
    leveraged = any("Leveraged ETF tactical sleeve" in note for note in report.notes)
    title = "Leveraged ETF Tactical Sleeve Dry Run" if leveraged else "Stock Research Lab V2 Dry Run"
    feature_labels = ("trend", "event", "recovery") if leveraged else ("momentum", "catalyst", "quality")
    worst_stress = report.portfolio_risk.get("worst_stress", {})
    account_risk = report.portfolio_risk.get("account_risk", {})
    account_flags = account_risk.get("risk_flags", []) if isinstance(account_risk, dict) else []
    market_session = report.audit.get("market_session", {})
    lines = [
        "Not financial advice; research brief for manual decision.",
        "",
        f"# {title}",
        "",
        "## Run Identity",
        f"- Run fingerprint: {report.audit.get('run_fingerprint', 'unknown')}",
        f"- Config fingerprint: {report.audit.get('config_fingerprint', 'unknown')}",
        f"- Data fingerprint: {report.audit.get('data_fingerprint', 'unknown')}",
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
        f"- Trading session: {market_session.get('as_of_date', 'unknown')} "
        f"({'open' if market_session.get('is_trading_session') else 'closed'}), "
        f"last session {market_session.get('last_session', 'unknown')}",
        "",
        "## Slate Risk",
        f"- Total proposed deployment: ${float(report.portfolio_risk.get('total_deployment', 0.0)):,.2f}",
        f"- Existing position value: ${float(report.portfolio_risk.get('existing_position_value', 0.0)):,.2f}",
        f"- Stress base: ${float(report.portfolio_risk.get('stress_base_value', report.portfolio_risk.get('total_deployment', 0.0))):,.2f} "
        f"{'including existing positions' if report.portfolio_risk.get('stress_base_includes_existing_positions') else 'proposed slate only'}",
        f"- Deployment/account: {float(report.portfolio_risk.get('deployment_pct_account', 0.0)):.2%}",
        f"- Cash after deployment: ${float(report.portfolio_risk.get('cash_after_deployment', report.portfolio.cash)):,.2f}",
        f"- Max pairwise correlation: {float(report.portfolio_risk.get('max_pairwise_correlation', 0.0)):.2f}",
        f"- Largest combined sector exposure: {_largest_exposure(report.portfolio_risk.get('combined_sector_exposure', {}))}",
        f"- Largest combined group exposure: {_largest_exposure(report.portfolio_risk.get('combined_correlation_group_exposure', {}))}",
        f"- Final risk gate: {report.risk_gate.get('status', 'unknown')}",
        (
            f"- Worst stress: {worst_stress.get('scenario', 'none')} "
            f"({_money(float(worst_stress.get('estimated_pnl', 0.0)))}, "
            f"{float(worst_stress.get('estimated_account_impact_pct', 0.0)):.2%})"
        ),
        f"- Risk flags: {', '.join(report.portfolio_risk.get('risk_flags', [])) or 'none'}",
        "",
        "## Account Risk",
        (
            f"- Trading allowed: {'yes' if account_risk.get('trading_allowed', True) else 'no'}"
        ),
        f"- Consecutive losses: {int(account_risk.get('consecutive_losses', 0))}",
        f"- Max realized drawdown: {_money(float(account_risk.get('max_realized_drawdown', 0.0)))} "
        f"({float(account_risk.get('max_realized_drawdown_pct', 0.0)):.2%})",
        f"- Realized PnL on {account_risk.get('as_of_date', 'n/a') or 'n/a'}: "
        f"{_money(float(account_risk.get('as_of_realized_pnl', 0.0)))} "
        f"({float(account_risk.get('as_of_realized_pnl_pct', 0.0)):.2%})",
        f"- Account flags: {', '.join(account_flags) or 'none'}",
        "",
        "## Position Review",
    ]
    if report.position_reviews:
        for review in report.position_reviews:
            unrealized = review.get("unrealized_return")
            unrealized_text = "n/a" if unrealized is None else f"{float(unrealized):.2%}"
            lines.append(
                f"- {review.get('symbol')}: {str(review.get('action', 'review')).upper()} "
                f"at ${float(review.get('current_price') or 0.0):,.2f}, "
                f"unrealized {unrealized_text}, triggers {', '.join(review.get('triggers', []))}"
            )
            lines.append(f"  Reason: {review.get('reason', '')}")
    else:
        lines.append("- No open positions supplied.")
    lines.extend(
        [
            "",
            "## Discovery Funnel",
        ]
    )
    discovery = report.discovery
    if discovery:
        selected = discovery.get("selected_symbols", [])
        missed = discovery.get("missed_moves", [])
        lines.extend(
            [
                f"- Source symbols scanned: {len(discovery.get('source_symbols', []))}",
                f"- Shortlisted symbols: {', '.join(str(symbol) for symbol in selected) or 'none'}",
                f"- Missed-move alerts: {len(missed) if isinstance(missed, list) else 0}",
                f"- As of: {discovery.get('as_of', 'unknown')}",
            ]
        )
        if isinstance(missed, list):
            for move in missed[:5]:
                if isinstance(move, dict):
                    lines.append(
                        f"- Missed move {move.get('symbol', 'unknown')}: "
                        f"5d {float(move.get('return_5d', 0.0)):.2%}, "
                        f"reasons {', '.join(str(reason) for reason in move.get('miss_reasons', []))}"
                    )
    else:
        lines.append("- Not run; pass --discover to enable the broad scan.")
    lines.extend(
        [
            "",
        "## Strategy Sweep",
        ]
    )
    sweep_items = report.strategy_sweep.get("symbols_analyzed", [])
    if sweep_items:
        for item in sweep_items[:5]:
            best = item.get("best_variant", {})
            lines.append(
                f"- {item.get('symbol')}: {item.get('variants_tested', 0)} variants, "
                f"pass/watch/fail {item.get('pass_count', 0)}/{item.get('watch_count', 0)}/{item.get('fail_count', 0)}, "
                f"best {best.get('variant_id', 'n/a')} ({best.get('validation_status', 'unknown')}, "
                f"rank {float(best.get('rank_score', 0.0)):.1f}, "
                f"OOS+ {float(best.get('out_of_sample_positive_ratio', 0.0)):.0%}, "
                f"OOS worst {float(best.get('out_of_sample_worst_return', 0.0)):.2%}, "
                f"robustness {float(best.get('robustness_score', 0.0)):.1f})"
            )
    else:
        lines.append("- Not run.")
    lines.extend(
        [
            "",
        "## Top Candidates",
        ]
    )

    for idx, candidate in enumerate(report.candidates[:10], start=1):
        backtest = ""
        if candidate.backtest_return is not None:
            label = "backtest return" if leveraged else "60d return"
            backtest = (
                f" | {label} {candidate.backtest_return:.2%}, "
                f"max drawdown {candidate.backtest_max_drawdown:.2%}"
            )
            if leveraged and candidate.validation_status != "unknown":
                backtest += f", validation {candidate.validation_status}"
                backtest += (
                    f", positive windows {candidate.backtest_positive_window_ratio:.0%}, "
                    f"worst window {candidate.backtest_worst_window_return:.2%}"
                )
                backtest += _format_backtest_analytics(candidate.backtest_analytics)
            elif candidate.validation_status != "unknown":
                backtest += (
                    f", validation {candidate.validation_status}, trades {candidate.backtest_trades}, "
                    f"win rate {candidate.backtest_win_rate:.0%}, profit factor {candidate.backtest_profit_factor:.2f}"
                )
                backtest += _format_backtest_analytics(candidate.backtest_analytics)
        lines.append(
            f"{idx}. {candidate.symbol}: score {candidate.score:.1f} "
            f"({feature_labels[0]} {candidate.momentum:.1f}, {feature_labels[1]} {candidate.catalyst:.1f}, "
            f"{feature_labels[2]} {candidate.quality:.1f}){backtest}"
        )

    catalyst_items = [
        candidate
        for candidate in report.candidates[:10]
        if candidate.catalyst_record.source_title or candidate.catalyst_record.event_type != "unknown"
    ]
    lines.extend(["", "## Catalyst Evidence"])
    if catalyst_items:
        for candidate in catalyst_items:
            record = candidate.catalyst_record
            source = record.source_title or "Untitled source"
            if record.source_url:
                source = f"[{source}]({record.source_url})"
            lines.append(
                f"- {candidate.symbol}: {record.event_type}, score {candidate.catalyst:.1f}, "
                f"confidence {record.source_confidence}, age {record.catalyst_age_days}d - {source}"
            )
    else:
        lines.append("- No structured catalyst feed supplied.")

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
            "## Trade Journal",
        ]
    )
    if report.trade_journal_summary:
        lines.extend(
            [
                f"- Closed trades: {int(report.trade_journal_summary.get('closed_trades', 0))}",
                f"- Win rate: {float(report.trade_journal_summary.get('win_rate', 0.0)):.2%}",
                f"- Total realized PnL: ${float(report.trade_journal_summary.get('total_realized_pnl', 0.0)):,.2f}",
                f"- Average return: {float(report.trade_journal_summary.get('average_return', 0.0)):.2%}",
                f"- Profit factor: {float(report.trade_journal_summary.get('profit_factor', 0.0)):.2f}",
                f"- Max drawdown: ${float(report.trade_journal_summary.get('max_drawdown', 0.0)):,.2f}",
            ]
        )
    else:
        lines.append("- Not supplied.")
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
