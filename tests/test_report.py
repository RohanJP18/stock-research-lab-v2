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
                backtest_return=0.08,
                backtest_max_drawdown=-0.04,
                backtest_trades=5,
                backtest_win_rate=0.6,
                backtest_profit_factor=1.8,
                validation_status="pass",
                backtest_positive_window_ratio=0.67,
                backtest_analytics={
                    "sharpe_ratio": 1.42,
                    "sortino_ratio": 2.31,
                    "calmar_ratio": 1.05,
                    "value_at_risk_95": -0.018,
                    "conditional_value_at_risk_95": -0.027,
                },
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
        audit={
            "run_fingerprint": "abc123def4567890",
            "config_fingerprint": "cfg123",
            "data_fingerprint": "data456",
        },
        portfolio_risk={
            "total_deployment": 60.0,
            "existing_position_value": 250.0,
            "stress_base_value": 310.0,
            "stress_base_includes_existing_positions": True,
            "deployment_pct_account": 0.0594,
            "cash_after_deployment": 950.0,
            "max_pairwise_correlation": 0.0,
            "combined_sector_exposure": {"Technology": 310.0},
            "combined_correlation_group_exposure": {"ai_semis": 310.0},
            "worst_stress": {
                "scenario": "leveraged_gap_-12pct",
                "estimated_pnl": -7.2,
                "estimated_account_impact_pct": -0.0071,
            },
            "account_risk": {
                "trading_allowed": False,
                "consecutive_losses": 3,
                "max_realized_drawdown": -12.0,
                "max_realized_drawdown_pct": -0.0119,
                "as_of_date": "2026-08-20",
                "as_of_realized_pnl": -8.5,
                "as_of_realized_pnl_pct": -0.0084,
                "risk_flags": ["account:consecutive_losses_gte_3"],
            },
            "risk_flags": [],
        },
        position_reviews=[
            {
                "symbol": "NVDA",
                "action": "trim",
                "current_price": 112.0,
                "unrealized_return": 0.12,
                "triggers": ["take_profit"],
                "reason": "Trim review triggered by take_profit.",
            }
        ],
        strategy_sweep={
            "symbols_analyzed": [
                {
                    "symbol": "NVDA",
                    "variants_tested": 2,
                    "pass_count": 1,
                    "watch_count": 1,
                    "fail_count": 0,
                    "best_variant": {
                        "variant_id": "hold3_stop5%_tp10%",
                        "rank_score": 120.0,
                        "validation_status": "pass",
                        "out_of_sample_positive_ratio": 0.67,
                        "out_of_sample_worst_return": -0.04,
                        "robustness_score": 24.2,
                    },
                }
            ]
        },
        trade_journal_summary={
            "closed_trades": 2,
            "win_rate": 0.5,
            "total_realized_pnl": 1.91,
            "average_return": 0.014,
            "profit_factor": 1.9363,
            "max_drawdown": -2.04,
        },
        risk_gate={
            "status": "passed_with_warnings",
            "accepted_count": 1,
            "blocked_count": 0,
            "blocking_flags": [],
        },
    )

    text = render_markdown_report(report)

    assert "Not financial advice" in text
    assert "Run fingerprint: abc123def4567890" in text
    assert "Config fingerprint: cfg123" in text
    assert "Data fingerprint: data456" in text
    assert "First-week live deployment cap: $200.00" in text
    assert "Total proposed deployment: $60.00" in text
    assert "Existing position value: $250.00" in text
    assert "Largest combined sector exposure: Technology $310.00" in text
    assert "Largest combined group exposure: ai_semis $310.00" in text
    assert "Final risk gate: passed_with_warnings" in text
    assert "Worst stress: leveraged_gap_-12pct (-$7.20, -0.71%)" in text
    assert "Stress base: $310.00 including existing positions" in text
    assert "Trading allowed: no" in text
    assert "Consecutive losses: 3" in text
    assert "account:consecutive_losses_gte_3" in text
    assert "Position Review" in text
    assert "NVDA: TRIM" in text
    assert "triggers take_profit" in text
    assert "OOS+ 67%" in text
    assert "OOS worst -4.00%" in text
    assert "robustness 24.2" in text
    assert "validation pass" in text
    assert "trades 5" in text
    assert "profit factor 1.80" in text
    assert "Sharpe 1.42" in text
    assert "CVaR95 -2.70%" in text
    assert "Closed trades: 2" in text
    assert "Approve exact orders: BUY $60.00 NVDA" in text


def test_leveraged_report_surfaces_validation_stability():
    report = ResearchReport(
        config=RunConfig(first_week_budget=150.0),
        portfolio=PortfolioSnapshot(account_value=1000, buying_power=800, cash=800),
        candidates=[
            CandidateScore(
                symbol="TQQQ",
                score=88,
                momentum=90,
                catalyst=70,
                quality=80,
                technical=90,
                regime_fit=70,
                risk_liquidity=75,
                thesis="leveraged",
                invalidation="invalidation",
                exit_plan="exit",
                backtest_return=0.12,
                backtest_max_drawdown=-0.07,
                validation_status="pass",
                backtest_positive_window_ratio=0.67,
                backtest_worst_window_return=-0.03,
                backtest_analytics={
                    "sharpe_ratio": 0.92,
                    "sortino_ratio": 1.44,
                    "calmar_ratio": 0.71,
                    "value_at_risk_95": -0.045,
                    "conditional_value_at_risk_95": -0.063,
                },
            )
        ],
        proposals=[],
        execution_approval_phrase="No orders proposed",
        notes=["Leveraged ETF tactical sleeve; research report only."],
    )

    text = render_markdown_report(report)

    assert "validation pass" in text
    assert "positive windows 67%" in text
    assert "worst window -3.00%" in text
    assert "Sortino 1.44" in text
