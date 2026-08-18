from stock_lab.data import SyntheticDataProvider
from stock_lab.signals import SignalScorer


def test_signal_scorer_prefers_quality_momentum_over_flat_names():
    provider = SyntheticDataProvider(
        symbols=["WIN", "FLAT", "DOWN"],
        trend_overrides={"WIN": 0.025, "FLAT": 0.0, "DOWN": -0.015},
    )
    prices = provider.get_price_history(["WIN", "FLAT", "DOWN"], lookback_days=120)
    scorer = SignalScorer()

    scores = scorer.score(prices, catalyst_scores={"WIN": 85, "FLAT": 50, "DOWN": 30})

    assert scores[0].symbol == "WIN"
    assert scores[-1].symbol == "DOWN"
    assert scores[0].score > scores[1].score > scores[2].score

