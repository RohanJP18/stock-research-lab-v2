from pathlib import Path

from stock_lab.data import SyntheticDataProvider
from stock_lab.engine import StockResearchEngine
from stock_lab.models import PortfolioSnapshot, RunConfig


def test_engine_runs_end_to_end_and_writes_auditable_report(tmp_path):
    cfg = RunConfig(
        universe=["ALPHA", "BETA", "GAMMA", "DELTA", "EPSILON"],
        first_week_budget=200.0,
        max_position_dollars=75.0,
        target_positions=3,
    )
    provider = SyntheticDataProvider(
        symbols=cfg.universe,
        trend_overrides={
            "ALPHA": 0.050,
            "BETA": 0.042,
            "GAMMA": 0.034,
            "DELTA": -0.004,
            "EPSILON": -0.011,
        },
    )
    engine = StockResearchEngine(cfg, provider)
    out = tmp_path / "run.json"

    report = engine.run(
        portfolio=PortfolioSnapshot(account_value=1010.0, buying_power=1010.0, cash=1010.0),
        output_path=out,
    )

    assert out.exists()
    assert report.proposals
    assert len(report.proposals) <= 3
    assert sum(order.dollar_amount for order in report.proposals) <= 200.0
    assert all(order.invalidation and order.exit_plan for order in report.proposals)
    assert all(order.score >= cfg.min_score for order in report.proposals)
    assert all(order.exit_rules.hard_stop_pct < 0 for order in report.proposals)
    assert report.execution_approval_phrase.startswith("Approve exact orders:")
    assert "ALPHA" in [candidate.symbol for candidate in report.candidates[:2]]
