from pathlib import Path
import json

import pytest

from stock_lab.data import SyntheticDataProvider
from stock_lab.data import DataProvider
from stock_lab.engine import StockResearchEngine
from stock_lab.models import PortfolioPosition, PortfolioSnapshot, RunConfig
from stock_lab.report_validator import ReportValidationError


class StaticDataProvider(DataProvider):
    def __init__(self, histories):
        self.histories = histories

    def get_price_history(self, symbols, lookback_days):
        return {symbol: self.histories[symbol] for symbol in symbols if symbol in self.histories}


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
            "ALPHA": 0.120,
            "BETA": 0.100,
            "GAMMA": 0.085,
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
    assert report.audit["engine"] == "stock"
    assert report.audit["backtest_engine"] == "vectorbt_stock_or_simple_fallback"
    assert len(report.audit["run_fingerprint"]) == 16
    assert len(report.audit["config_fingerprint"]) == 16
    assert len(report.audit["data_fingerprint"]) == 16
    assert f"RUN {report.audit['run_fingerprint']}" in report.execution_approval_phrase
    assert "ALPHA" in report.audit["data_ranges"]
    assert "pandas" in report.audit["package_versions"]
    assert report.portfolio_risk["total_deployment"] == round(sum(order.dollar_amount for order in report.proposals), 2)
    assert all(candidate.validation_status in {"pass", "watch", "fail"} for candidate in report.candidates)


def test_engine_rejects_stale_history_when_fresh_data_required():
    import pandas as pd

    frame = pd.DataFrame(
        {"Close": [100.0 + idx for idx in range(80)], "Volume": [1000] * 80},
        index=pd.bdate_range(end="2026-08-19", periods=80),
    )
    cfg = RunConfig(universe=["ALPHA"], require_fresh_data=True)

    with pytest.raises(ValueError, match="latest required trading session"):
        StockResearchEngine(cfg, StaticDataProvider({"ALPHA": frame})).run(
            portfolio=PortfolioSnapshot(account_value=1000.0, buying_power=1000.0, cash=1000.0),
        )


def test_engine_can_use_hrp_allocator_end_to_end(tmp_path):
    cfg = RunConfig(
        universe=["ALPHA", "BETA", "GAMMA", "DELTA"],
        first_week_budget=150.0,
        max_position_dollars=75.0,
        target_positions=3,
        allocation_model="hrp",
    )
    provider = SyntheticDataProvider(
        symbols=cfg.universe,
        trend_overrides={"ALPHA": 0.120, "BETA": 0.100, "GAMMA": 0.085, "DELTA": -0.004},
    )
    report = StockResearchEngine(cfg, provider).run(
        portfolio=PortfolioSnapshot(account_value=1010.0, buying_power=1010.0, cash=1010.0),
        output_path=tmp_path / "hrp_run.json",
    )

    assert report.proposals
    assert sum(order.dollar_amount for order in report.proposals) <= 150.0
    assert max(order.dollar_amount for order in report.proposals) <= 75.0
    assert report.audit["allocation_model"] == "hrp"
    assert "risk_flags" in report.portfolio_risk


def test_engine_can_attach_trade_journal_summary(tmp_path):
    journal_path = tmp_path / "journal.json"
    journal_path.write_text(
        json.dumps(
            [
                {
                    "symbol": "ALPHA",
                    "side": "buy",
                    "entry_date": "2026-08-01",
                    "exit_date": "2026-08-02",
                    "entry_price": 100.0,
                    "exit_price": 105.0,
                    "dollar_amount": 50.0,
                    "strategy": "stock",
                }
            ]
        ),
        encoding="utf-8",
    )
    cfg = RunConfig(universe=["ALPHA", "BETA"], first_week_budget=100.0)
    provider = SyntheticDataProvider(symbols=cfg.universe, trend_overrides={"ALPHA": 0.04, "BETA": 0.02})

    report = StockResearchEngine(cfg, provider, trade_journal_path=journal_path).run(
        portfolio=PortfolioSnapshot(account_value=1010.0, buying_power=1010.0, cash=1010.0),
    )

    assert report.trade_journal_summary["closed_trades"] == 1
    assert report.trade_journal_summary["total_realized_pnl"] == 2.5


def test_engine_blocks_new_orders_when_trade_journal_triggers_account_kill_switch(tmp_path):
    journal_path = tmp_path / "journal.json"
    journal_path.write_text(
        json.dumps(
            [
                {
                    "symbol": "ALPHA",
                    "side": "buy",
                    "entry_date": "2026-08-01",
                    "exit_date": "2026-08-02",
                    "entry_price": 100.0,
                    "exit_price": 96.0,
                    "dollar_amount": 100.0,
                    "strategy": "stock",
                },
                {
                    "symbol": "BETA",
                    "side": "buy",
                    "entry_date": "2026-08-03",
                    "exit_date": "2026-08-04",
                    "entry_price": 100.0,
                    "exit_price": 95.0,
                    "dollar_amount": 100.0,
                    "strategy": "stock",
                },
                {
                    "symbol": "GAMMA",
                    "side": "buy",
                    "entry_date": "2026-08-05",
                    "exit_date": "2026-08-06",
                    "entry_price": 100.0,
                    "exit_price": 97.0,
                    "dollar_amount": 100.0,
                    "strategy": "stock",
                },
            ]
        ),
        encoding="utf-8",
    )
    cfg = RunConfig(universe=["ALPHA", "BETA", "GAMMA"], first_week_budget=150.0)
    provider = SyntheticDataProvider(
        symbols=cfg.universe,
        trend_overrides={"ALPHA": 0.12, "BETA": 0.10, "GAMMA": 0.085},
    )

    report = StockResearchEngine(cfg, provider, trade_journal_path=journal_path).run(
        portfolio=PortfolioSnapshot(account_value=1000.0, buying_power=1000.0, cash=1000.0),
    )

    assert report.proposals == []
    assert report.risk_gate["status"] == "blocked"
    assert "account:consecutive_losses_gte_3" in report.risk_gate["blocking_flags"]
    assert report.portfolio_risk["account_risk"]["trading_allowed"] is False


def test_engine_uses_structured_catalyst_feed(tmp_path):
    catalyst_path = tmp_path / "catalysts.json"
    catalyst_path.write_text(
        json.dumps(
            [
                {
                    "symbol": "ALPHA",
                    "event_type": "earnings",
                    "earnings_surprise": "positive",
                    "guidance_revision": "positive",
                    "analyst_revision_30d": 4,
                    "major_product_event": True,
                    "sector_strength": "strong",
                    "catalyst_age_days": 2,
                    "source_confidence": "high",
                    "source_title": "Alpha catalyst",
                }
            ]
        ),
        encoding="utf-8",
    )
    cfg = RunConfig(universe=["ALPHA", "BETA"], first_week_budget=100.0)
    provider = SyntheticDataProvider(symbols=cfg.universe, trend_overrides={"ALPHA": 0.0, "BETA": 0.0})

    report = StockResearchEngine(cfg, provider, catalyst_feed_path=catalyst_path).run(
        portfolio=PortfolioSnapshot(account_value=1010.0, buying_power=1010.0, cash=1010.0),
    )

    alpha = next(candidate for candidate in report.candidates if candidate.symbol == "ALPHA")
    assert alpha.catalyst >= 80
    assert alpha.catalyst_record.event_type == "earnings"
    assert alpha.catalyst_record.source_title == "Alpha catalyst"


def test_engine_blocks_executable_orders_when_final_risk_gate_fails(monkeypatch):
    cfg = RunConfig(
        universe=["ALPHA", "BETA", "GAMMA"],
        first_week_budget=200.0,
        max_position_dollars=75.0,
        target_positions=3,
    )
    provider = SyntheticDataProvider(
        symbols=cfg.universe,
        trend_overrides={"ALPHA": 0.12, "BETA": 0.10, "GAMMA": 0.085},
    )

    def hard_risk(proposals, portfolio, histories):
        return {
            "total_deployment": sum(order.dollar_amount for order in proposals),
            "risk_flags": ["stress:worst_case_gt_3pct_account"],
            "worst_stress": {
                "scenario": "leveraged_gap_-12pct",
                "estimated_pnl": -50.0,
                "estimated_account_impact_pct": -0.05,
            },
        }

    monkeypatch.setattr("stock_lab.engine.build_portfolio_risk_summary", hard_risk)
    report = StockResearchEngine(cfg, provider).run(
        portfolio=PortfolioSnapshot(account_value=1000.0, buying_power=1000.0, cash=1000.0),
    )

    assert report.proposals == []
    assert report.execution_approval_phrase == "No orders proposed"
    assert report.risk_gate["status"] == "blocked"
    assert report.risk_gate["blocked_count"] > 0


def test_engine_blocks_orders_that_stack_on_existing_exposure():
    cfg = RunConfig(universe=["ALPHA"], first_week_budget=100.0)
    provider = SyntheticDataProvider(symbols=cfg.universe, trend_overrides={"ALPHA": 0.12})

    report = StockResearchEngine(cfg, provider).run(
        portfolio=PortfolioSnapshot(
            account_value=1000.0,
            buying_power=1000.0,
            cash=1000.0,
            positions=[
                PortfolioPosition(
                    symbol="ALPHA",
                    market_value=480.0,
                    sector="Unknown",
                    correlation_group="ALPHA",
                )
            ],
        ),
    )

    assert report.proposals == []
    assert report.execution_approval_phrase == "No orders proposed"
    assert report.risk_gate["status"] == "blocked"
    assert "correlation:combined_gt_50pct_account" in report.risk_gate["blocking_flags"]


def test_engine_blocks_failed_backtest_candidates(monkeypatch):
    cfg = RunConfig(universe=["ALPHA"], first_week_budget=100.0)
    provider = SyntheticDataProvider(symbols=cfg.universe, trend_overrides={"ALPHA": 0.05})

    def failed_validation(self, candidates, histories):
        for candidate in candidates:
            candidate.backtest_return = -0.01
            candidate.backtest_max_drawdown = -0.10
            candidate.validation_status = "fail"
            candidate.validation_reason = "Backtest validation failed: negative edge."
        return candidates

    monkeypatch.setattr("stock_lab.engine.Backtester.annotate", failed_validation)
    report = StockResearchEngine(cfg, provider).run(
        portfolio=PortfolioSnapshot(account_value=1000.0, buying_power=1000.0, cash=1000.0),
    )

    assert report.proposals == []
    assert report.execution_approval_phrase == "No orders proposed"
    assert report.candidates[0].validation_status == "fail"


def test_engine_does_not_allocate_budget_to_failed_validation_candidate(monkeypatch):
    cfg = RunConfig(
        universe=["ALPHA", "BETA"],
        first_week_budget=100.0,
        max_position_dollars=75.0,
        target_positions=1,
        allocation_model="hrp",
    )
    provider = SyntheticDataProvider(
        symbols=cfg.universe,
        trend_overrides={"ALPHA": 0.12, "BETA": 0.11},
    )

    def mixed_validation(self, candidates, histories):
        for candidate in candidates:
            candidate.backtest_return = 0.05
            candidate.backtest_max_drawdown = -0.03
            candidate.backtest_trades = 5
            candidate.backtest_profit_factor = 1.5
            candidate.validation_status = "watch"
            candidate.validation_reason = "Validation watch."
        candidates[0].validation_status = "fail"
        candidates[0].validation_reason = "Backtest validation failed: negative edge."
        return candidates

    monkeypatch.setattr("stock_lab.engine.Backtester.annotate", mixed_validation)
    report = StockResearchEngine(cfg, provider).run(
        portfolio=PortfolioSnapshot(account_value=1000.0, buying_power=1000.0, cash=1000.0),
    )

    assert report.candidates[0].validation_status == "fail"
    assert [order.symbol for order in report.proposals] == [report.candidates[1].symbol]


def test_engine_validates_report_before_writing_output(tmp_path, monkeypatch):
    cfg = RunConfig(universe=["ALPHA"], first_week_budget=100.0)
    provider = SyntheticDataProvider(symbols=cfg.universe, trend_overrides={"ALPHA": 0.12})
    out = tmp_path / "invalid_report.json"

    def fail_validation(report):
        raise ReportValidationError("boom")

    monkeypatch.setattr("stock_lab.engine.validate_report", fail_validation)

    with pytest.raises(ReportValidationError, match="boom"):
        StockResearchEngine(cfg, provider).run(
            portfolio=PortfolioSnapshot(account_value=1000.0, buying_power=1000.0, cash=1000.0),
            output_path=out,
        )

    assert not out.exists()
