import numpy as np
import pandas as pd

from stock_lab.discovery import DiscoveryConfig, MarketDiscoveryFunnel
from stock_lab.missed_move_audit import audit_missed_moves


def history(values, volumes=None):
    volumes = volumes or [1_000_000] * len(values)
    return pd.DataFrame(
        {"Close": values, "Volume": volumes},
        index=pd.bdate_range("2026-01-01", periods=len(values)),
    )


def test_discount_recovery_is_discovered_and_explained():
    values = [100.0] * 70
    values[45:60] = np.linspace(100.0, 72.0, 15).tolist()
    values[60:] = np.linspace(72.0, 86.0, 10).tolist()
    volumes = [1_000_000] * 69 + [4_000_000]

    report = MarketDiscoveryFunnel(DiscoveryConfig(top_n=5)).discover(
        {"BLOOM": history(values, volumes)},
        anchor_symbols=["BLOOM"],
    )

    candidate = report.by_symbol["BLOOM"]
    assert "discount_recovery" in candidate.categories
    assert candidate.drawdown_from_high < -0.10
    assert candidate.return_5d > 0.05
    assert candidate.symbol in report.selected_symbols
    assert "recovery" in candidate.thesis.lower()


def test_falling_knife_discount_does_not_get_promoted():
    values = [100.0] * 45 + list(np.linspace(100.0, 55.0, 35))
    report = MarketDiscoveryFunnel(DiscoveryConfig(top_n=5, min_discovery_score=60)).discover(
        {"FALL": history(values)},
    )

    candidate = report.by_symbol["FALL"]
    assert candidate.drawdown_from_high < -0.30
    assert "discount_recovery" not in candidate.categories
    assert candidate.symbol not in report.selected_symbols


def test_breakout_continuation_can_enter_shortlist():
    values = list(np.linspace(80.0, 100.0, 60)) + list(np.linspace(101.0, 135.0, 20))
    volumes = [1_000_000] * 79 + [3_500_000]
    report = MarketDiscoveryFunnel(DiscoveryConfig(top_n=2)).discover(
        {"BREAK": history(values, volumes)},
    )

    candidate = report.by_symbol["BREAK"]
    assert "breakout" in candidate.categories
    assert candidate.breakout_score >= 75
    assert candidate.symbol in report.selected_symbols


def test_existing_holdings_are_retained_even_when_not_top_scoring():
    histories = {
        "WIN": history(list(np.linspace(80.0, 140.0, 80))),
        "HOLD": history(list(np.linspace(100.0, 82.0, 80))),
    }
    report = MarketDiscoveryFunnel(DiscoveryConfig(top_n=1)).discover(
        histories,
        current_holdings=["HOLD"],
    )

    assert "HOLD" in report.selected_symbols
    assert "current_holding" in report.by_symbol["HOLD"].categories


def test_missed_move_audit_identifies_symbol_outside_previous_universe():
    values = [100.0] * 55 + list(np.linspace(100.0, 110.0, 20)) + list(np.linspace(110.0, 135.0, 5))
    result = audit_missed_moves(
        {"MOVER": history(values)},
        previous_universe=["MSFT", "AAPL"],
        min_return_5d=0.15,
    )

    assert len(result) == 1
    assert result[0].symbol == "MOVER"
    assert result[0].return_5d > 0.15
    assert "not_in_previous_universe" in result[0].miss_reasons


def test_discovery_respects_explicit_as_of_cutoff():
    values = [100.0] * 60 + list(np.linspace(100.0, 180.0, 20))
    frame = history(values)
    cutoff = frame.index[59]

    report = MarketDiscoveryFunnel().discover({"FUTURE": frame}, as_of=cutoff)

    candidate = report.by_symbol["FUTURE"]
    assert candidate.return_5d == 0.0
    assert candidate.return_20d == 0.0
    assert report.as_of == cutoff.date().isoformat()


def test_discovery_excludes_history_before_required_latest_session():
    frame = history([100.0] * 80)

    report = MarketDiscoveryFunnel().discover(
        {"STALE": frame},
        required_latest=pd.Timestamp("2026-06-01"),
    )

    assert report.selected_symbols == []
    assert report.excluded_symbols["STALE"] == "stale_history_before_required_session"
