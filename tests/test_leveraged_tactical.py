import json

import pandas as pd
import pytest

from stock_lab.data import DataProvider
from stock_lab.leveraged import LeveragedETFConfig, LeveragedTacticalEngine
from stock_lab.models import PortfolioSnapshot
from stock_lab.report_validator import ReportValidationError


class StaticDataProvider(DataProvider):
    def __init__(self, histories):
        self.histories = histories

    def get_price_history(self, symbols, lookback_days):
        return {symbol: self.histories[symbol] for symbol in symbols if symbol in self.histories}


def frame(prices, volume=5_000_000):
    index = pd.bdate_range(end=pd.Timestamp("2026-08-20"), periods=len(prices))
    return pd.DataFrame({"Close": prices, "Volume": [volume] * len(prices)}, index=index)


def portfolio():
    return PortfolioSnapshot(account_value=1000.0, buying_power=850.0, cash=850.0)


def test_leveraged_engine_blocks_new_longs_in_weak_regime_by_default(tmp_path):
    histories = {
        "QQQ": frame([100] * 80 + [96, 95, 94, 95, 96]),
        "SPY": frame([100] * 85),
        "TQQQ": frame([80] * 50 + [70, 72, 74, 76, 78] * 7),
    }
    cfg = LeveragedETFConfig(universe=["TQQQ"], target_positions=2)
    report = LeveragedTacticalEngine(cfg, StaticDataProvider(histories)).run(portfolio(), tmp_path / "run.json")

    assert report.market_regime.label in {"weak", "risk_off"}
    assert report.proposals == []
    assert report.execution_approval_phrase == "No orders proposed"
    assert any("weak/risk-off" in note for note in report.notes)
    assert report.audit["engine"] == "leveraged"
    assert len(report.audit["run_fingerprint"]) == 16
    assert "TQQQ" in report.audit["data_ranges"]
    assert report.portfolio_risk["total_deployment"] == 0.0
    assert report.strategy_sweep["symbols_analyzed"]
    assert report.strategy_sweep["symbols_analyzed"][0]["symbol"] == "TQQQ"
    assert "best_variant" in report.strategy_sweep["symbols_analyzed"][0]


def test_leveraged_engine_rejects_falling_knife_even_when_discounted():
    histories = {
        "QQQ": frame(list(range(100, 185))),
        "SPY": frame(list(range(100, 185))),
        "SOXL": frame([160] * 40 + [150, 140, 130, 118, 105, 92, 82, 72, 64, 58] + [57] * 35),
    }
    cfg = LeveragedETFConfig(universe=["SOXL"], allow_weak_regime=True)
    report = LeveragedTacticalEngine(cfg, StaticDataProvider(histories)).run(portfolio())

    candidate = next(item for item in report.candidates if item.symbol == "SOXL")
    assert "Falling knife" in candidate.invalidation
    assert report.proposals == []


def test_leveraged_engine_generates_tiny_bounded_proposals_for_recovery_setup():
    tqqq_prices = [100] * 30 + [95, 90, 86, 84, 83, 85, 88, 91, 94, 98] + list(range(99, 144))
    upro_prices = [100] * 30 + [97, 95, 93, 94, 96, 99] + list(range(100, 149))
    histories = {
        "QQQ": frame(list(range(100, 185))),
        "SPY": frame(list(range(100, 185))),
        "TQQQ": frame(tqqq_prices),
        "UPRO": frame(upro_prices),
    }
    cfg = LeveragedETFConfig(universe=["TQQQ", "UPRO"], target_positions=2, max_total_deployment=125.0)
    report = LeveragedTacticalEngine(cfg, StaticDataProvider(histories)).run(portfolio())

    assert report.market_regime.label == "strong"
    assert 1 <= len(report.proposals) <= 2
    assert sum(order.dollar_amount for order in report.proposals) <= 125.0
    assert max(order.dollar_amount for order in report.proposals) <= 75.0
    assert all("Hard stop -5%" in order.exit_plan for order in report.proposals)
    assert report.execution_approval_phrase.startswith("Approve exact orders:")
    assert f"RUN {report.audit['run_fingerprint']}" in report.execution_approval_phrase


def test_leveraged_walk_forward_uses_prior_day_signal_for_trade_annotation():
    prices = [100] * 30 + [95, 90, 86, 84, 83, 85, 88, 91, 94, 98] + list(range(99, 144))
    histories = {
        "QQQ": frame(list(range(100, 185))),
        "SPY": frame(list(range(100, 185))),
        "TQQQ": frame(prices),
    }
    cfg = LeveragedETFConfig(universe=["TQQQ"], allow_weak_regime=True)
    report = LeveragedTacticalEngine(cfg, StaticDataProvider(histories)).run(portfolio())

    candidate = next(item for item in report.candidates if item.symbol == "TQQQ")
    assert candidate.backtest_return is not None
    assert candidate.backtest_max_drawdown is not None
    assert candidate.backtest_positive_window_ratio >= 0.0
    assert candidate.backtest_worst_window_return <= candidate.backtest_avg_window_return
    assert "VectorBT" in candidate.thesis
    assert "walk-forward" in candidate.thesis


def test_leveraged_engine_falls_back_when_vectorbt_is_unavailable(monkeypatch):
    prices = [100] * 30 + [95, 90, 86, 84, 83, 85, 88, 91, 94, 98] + list(range(99, 144))
    histories = {
        "QQQ": frame(list(range(100, 185))),
        "SPY": frame(list(range(100, 185))),
        "TQQQ": frame(prices),
    }
    cfg = LeveragedETFConfig(universe=["TQQQ"], allow_weak_regime=True)

    def unavailable(*args, **kwargs):
        raise RuntimeError("VectorBT missing")

    monkeypatch.setattr(LeveragedTacticalEngine, "_annotate_vectorbt", unavailable)
    report = LeveragedTacticalEngine(cfg, StaticDataProvider(histories)).run(portfolio())

    candidate = next(item for item in report.candidates if item.symbol == "TQQQ")
    assert candidate.backtest_return is not None
    assert "simple walk-forward" in candidate.thesis


def test_leveraged_engine_blocks_orders_when_backtest_validation_fails(monkeypatch):
    tqqq_prices = [100] * 30 + [95, 90, 86, 84, 83, 85, 88, 91, 94, 98] + list(range(99, 144))
    histories = {
        "QQQ": frame(list(range(100, 185))),
        "SPY": frame(list(range(100, 185))),
        "TQQQ": frame(tqqq_prices),
    }
    cfg = LeveragedETFConfig(universe=["TQQQ"], target_positions=1)

    def failed_backtest(self, setups, histories):
        for setup in setups:
            setup.backtest_engine = "vectorbt"
            setup.walk_forward_return = -0.12
            setup.walk_forward_max_drawdown = -0.24
            setup.walk_forward_trades = 8
            setup.win_rate = 0.25
            setup.profit_factor = 0.55
            setup.validation_status = "fail"
            setup.validation_reason = "Backtest validation failed: negative edge."
        return setups

    monkeypatch.setattr(LeveragedTacticalEngine, "_annotate_vectorbt", failed_backtest)
    report = LeveragedTacticalEngine(cfg, StaticDataProvider(histories)).run(portfolio())

    candidate = next(item for item in report.candidates if item.symbol == "TQQQ")
    assert report.proposals == []
    assert candidate.validation_status == "fail"
    assert "Backtest validation failed" in candidate.invalidation


def test_leveraged_engine_can_attach_trade_journal_summary(tmp_path):
    journal_path = tmp_path / "journal.json"
    journal_path.write_text(
        json.dumps(
            [
                {
                    "symbol": "TQQQ",
                    "side": "buy",
                    "entry_date": "2026-08-01",
                    "exit_date": "2026-08-02",
                    "entry_price": 100.0,
                    "exit_price": 103.0,
                    "dollar_amount": 50.0,
                    "strategy": "leveraged_tactical",
                }
            ]
        ),
        encoding="utf-8",
    )
    histories = {
        "QQQ": frame(list(range(100, 185))),
        "SPY": frame(list(range(100, 185))),
        "TQQQ": frame([100] * 30 + [95, 90, 86, 84, 83, 85, 88, 91, 94, 98] + list(range(99, 144))),
    }
    cfg = LeveragedETFConfig(universe=["TQQQ"])

    report = LeveragedTacticalEngine(cfg, StaticDataProvider(histories), trade_journal_path=journal_path).run(portfolio())

    assert report.trade_journal_summary["closed_trades"] == 1
    assert report.trade_journal_summary["total_realized_pnl"] == 1.5


def test_leveraged_engine_blocks_new_orders_when_trade_journal_triggers_account_kill_switch(tmp_path):
    journal_path = tmp_path / "journal.json"
    journal_path.write_text(
        json.dumps(
            [
                {
                    "symbol": "TQQQ",
                    "side": "buy",
                    "entry_date": "2026-08-01",
                    "exit_date": "2026-08-02",
                    "entry_price": 100.0,
                    "exit_price": 96.0,
                    "dollar_amount": 100.0,
                    "strategy": "leveraged_tactical",
                },
                {
                    "symbol": "SOXL",
                    "side": "buy",
                    "entry_date": "2026-08-03",
                    "exit_date": "2026-08-04",
                    "entry_price": 100.0,
                    "exit_price": 95.0,
                    "dollar_amount": 100.0,
                    "strategy": "leveraged_tactical",
                },
                {
                    "symbol": "UPRO",
                    "side": "buy",
                    "entry_date": "2026-08-05",
                    "exit_date": "2026-08-06",
                    "entry_price": 100.0,
                    "exit_price": 97.0,
                    "dollar_amount": 100.0,
                    "strategy": "leveraged_tactical",
                },
            ]
        ),
        encoding="utf-8",
    )
    histories = {
        "QQQ": frame(list(range(100, 185))),
        "SPY": frame(list(range(100, 185))),
        "TQQQ": frame([100] * 30 + [95, 90, 86, 84, 83, 85, 88, 91, 94, 98] + list(range(99, 144))),
    }
    cfg = LeveragedETFConfig(universe=["TQQQ"], target_positions=1)

    report = LeveragedTacticalEngine(
        cfg,
        StaticDataProvider(histories),
        trade_journal_path=journal_path,
    ).run(portfolio())

    assert report.proposals == []
    assert report.risk_gate["status"] == "blocked"
    assert "account:consecutive_losses_gte_3" in report.risk_gate["blocking_flags"]
    assert report.portfolio_risk["account_risk"]["trading_allowed"] is False


def test_leveraged_engine_uses_structured_catalyst_feed(tmp_path):
    catalyst_path = tmp_path / "catalysts.json"
    catalyst_path.write_text(
        json.dumps(
            [
                {
                    "symbol": "TQQQ",
                    "event_type": "macro",
                    "guidance_revision": "positive",
                    "major_product_event": True,
                    "sector_strength": "strong",
                    "catalyst_age_days": 1,
                    "source_confidence": "high",
                    "source_title": "FOMC risk-on catalyst",
                }
            ]
        ),
        encoding="utf-8",
    )
    histories = {
        "QQQ": frame(list(range(100, 185))),
        "SPY": frame(list(range(100, 185))),
        "TQQQ": frame([100] * 30 + [95, 90, 86, 84, 83, 85, 88, 91, 94, 98] + list(range(99, 144))),
    }
    cfg = LeveragedETFConfig(universe=["TQQQ"], allow_weak_regime=True)

    report = LeveragedTacticalEngine(cfg, StaticDataProvider(histories), catalyst_feed_path=catalyst_path).run(portfolio())

    candidate = next(candidate for candidate in report.candidates if candidate.symbol == "TQQQ")
    assert candidate.catalyst >= 80
    assert candidate.catalyst_record.event_type == "macro"
    assert candidate.catalyst_record.source_title == "FOMC risk-on catalyst"


def test_leveraged_engine_blocks_executable_orders_when_final_risk_gate_fails(monkeypatch):
    histories = {
        "QQQ": frame(list(range(100, 185))),
        "SPY": frame(list(range(100, 185))),
        "TQQQ": frame([100] * 30 + [95, 90, 86, 84, 83, 85, 88, 91, 94, 98] + list(range(99, 144))),
    }
    cfg = LeveragedETFConfig(universe=["TQQQ"], target_positions=1)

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

    monkeypatch.setattr("stock_lab.leveraged.build_portfolio_risk_summary", hard_risk)
    report = LeveragedTacticalEngine(cfg, StaticDataProvider(histories)).run(portfolio())

    assert report.proposals == []
    assert report.execution_approval_phrase == "No orders proposed"
    assert report.risk_gate["status"] == "blocked"
    assert report.risk_gate["blocked_count"] > 0


def test_leveraged_engine_validates_report_before_writing_output(tmp_path, monkeypatch):
    histories = {
        "QQQ": frame(list(range(100, 185))),
        "SPY": frame(list(range(100, 185))),
        "TQQQ": frame([100] * 30 + [95, 90, 86, 84, 83, 85, 88, 91, 94, 98] + list(range(99, 144))),
    }
    cfg = LeveragedETFConfig(universe=["TQQQ"], target_positions=1)
    out = tmp_path / "invalid_leveraged.json"

    def fail_validation(report):
        raise ReportValidationError("boom")

    monkeypatch.setattr("stock_lab.leveraged.validate_report", fail_validation)

    with pytest.raises(ReportValidationError, match="boom"):
        LeveragedTacticalEngine(cfg, StaticDataProvider(histories)).run(portfolio(), out)

    assert not out.exists()
