import math

import pandas as pd

from stock_lab.leveraged import LeveragedETFConfig
from stock_lab.strategy_sweep import LeveragedParameterSweeper


def frame(prices, volume=5_000_000):
    index = pd.bdate_range(end=pd.Timestamp("2026-08-20"), periods=len(prices))
    return pd.DataFrame({"Close": prices, "Volume": [volume] * len(prices)}, index=index)


def test_leveraged_parameter_sweep_returns_ranked_variants():
    history = frame([100] * 70 + [96, 94, 92, 94, 97, 101, 105, 109, 112, 116] + list(range(117, 180)))
    cfg = LeveragedETFConfig(max_hold_days=3, hard_stop_pct=-0.05, take_profit_trim_pct=0.10)
    sweeper = LeveragedParameterSweeper(
        hold_days=[2, 4],
        hard_stops=[-0.04, -0.06],
        take_profits=[0.08, 0.12],
    )

    results = sweeper.run_symbol("TQQQ", history, cfg, top_n=4)

    assert len(results) == 4
    assert all(result.symbol == "TQQQ" for result in results)
    assert all(result.variant_id for result in results)
    assert all(result.params["max_hold_days"] in {2, 4} for result in results)
    assert all(result.validation_status in {"pass", "watch", "fail"} for result in results)
    assert all(math.isfinite(result.rank_score) for result in results)
    assert [result.rank_score for result in results] == sorted(
        [result.rank_score for result in results],
        reverse=True,
    )


def test_leveraged_parameter_sweep_summarizes_stability():
    history = frame([100] * 90 + list(range(101, 150)) + [150, 147, 144, 141, 138, 135] * 12)
    cfg = LeveragedETFConfig(max_hold_days=3, hard_stop_pct=-0.05, take_profit_trim_pct=0.10)

    summary = LeveragedParameterSweeper(
        hold_days=[2, 3],
        hard_stops=[-0.05],
        take_profits=[0.08],
    ).summarize("SOXL", history, cfg)

    assert summary["symbol"] == "SOXL"
    assert summary["variants_tested"] == 2
    assert summary["best_variant"]["variant_id"]
    assert "pass_count" in summary
    assert "watch_count" in summary
    assert "fail_count" in summary
    assert summary["best_variant"]["positive_window_ratio"] >= 0.0


def test_leveraged_parameter_sweep_reports_out_of_sample_folds_with_gap():
    history = frame([100] * 80 + list(range(101, 175)) + [174, 176, 179, 181, 184, 188] * 8)
    cfg = LeveragedETFConfig(max_hold_days=3, hard_stop_pct=-0.05, take_profit_trim_pct=0.10)

    result = LeveragedParameterSweeper(
        hold_days=[3],
        hard_stops=[-0.05],
        take_profits=[0.10],
        cv_splits=3,
        cv_gap=2,
    ).run_symbol("TQQQ", history, cfg, top_n=1)[0]

    assert result.out_of_sample_folds
    assert result.out_of_sample_positive_ratio >= 0.0
    assert result.out_of_sample_worst_return <= result.out_of_sample_avg_return
    for fold in result.out_of_sample_folds:
        train_end = pd.Timestamp(fold["train_end"])
        test_start = pd.Timestamp(fold["test_start"])
        assert len(pd.bdate_range(train_end, test_start)) >= 3


def test_leveraged_parameter_sweep_penalizes_fragile_out_of_sample_results():
    fragile_history = frame(
        [100] * 80
        + list(range(101, 180))
        + [180, 176, 172, 168, 164, 160, 156, 152, 148, 144] * 8
    )
    steady_history = frame([100] * 80 + list(range(101, 260)))
    cfg = LeveragedETFConfig(max_hold_days=3, hard_stop_pct=-0.05, take_profit_trim_pct=0.10)
    sweeper = LeveragedParameterSweeper(hold_days=[3], hard_stops=[-0.05], take_profits=[0.10])

    fragile = sweeper.run_symbol("SOXL", fragile_history, cfg, top_n=1)[0]
    steady = sweeper.run_symbol("TQQQ", steady_history, cfg, top_n=1)[0]

    assert fragile.out_of_sample_worst_return < 0
    assert steady.out_of_sample_positive_ratio >= fragile.out_of_sample_positive_ratio
    assert steady.robustness_score > fragile.robustness_score
