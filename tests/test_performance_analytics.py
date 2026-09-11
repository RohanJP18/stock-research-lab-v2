import math

import pandas as pd

from stock_lab.performance_analytics import QuantStatsAnalyzer


def test_quantstats_analyzer_returns_professional_risk_metrics():
    returns = pd.Series(
        [0.012, -0.004, 0.009, 0.015, -0.011, 0.006, 0.004, -0.003, 0.018, 0.007],
        index=pd.bdate_range("2026-01-01", periods=10),
    )

    metrics = QuantStatsAnalyzer().summarize(returns)

    assert metrics["engine"] == "quantstats"
    assert metrics["observations"] == 10
    for key in [
        "total_return",
        "annualized_return",
        "annualized_volatility",
        "sharpe_ratio",
        "sortino_ratio",
        "calmar_ratio",
        "max_drawdown",
        "value_at_risk_95",
        "conditional_value_at_risk_95",
        "gain_to_pain_ratio",
        "ulcer_index",
    ]:
        assert key in metrics
        assert math.isfinite(float(metrics[key]))


def test_quantstats_analyzer_handles_empty_return_stream():
    metrics = QuantStatsAnalyzer().summarize(pd.Series(dtype=float))

    assert metrics["engine"] == "quantstats"
    assert metrics["observations"] == 0
    assert metrics["total_return"] == 0.0
    assert metrics["sharpe_ratio"] == 0.0
