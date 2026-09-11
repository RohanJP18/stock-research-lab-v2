from stock_lab.allocation import PyPortfolioHRPAllocator, VolatilityAllocator
from stock_lab.data import SyntheticDataProvider
from stock_lab.models import CandidateScore, MarketRegime, RunConfig


def candidate(symbol, score):
    return CandidateScore(
        symbol=symbol,
        score=score,
        momentum=score,
        catalyst=70,
        quality=70,
        technical=70,
        regime_fit=70,
        risk_liquidity=70,
        thesis="thesis",
        invalidation="invalidation",
        exit_plan="exit",
    )


def test_volatility_allocator_respects_budget_and_caps():
    cfg = RunConfig(first_week_budget=200.0, max_position_dollars=75.0, target_positions=3)
    provider = SyntheticDataProvider(
        symbols=["LOWVOL", "MIDVOL", "HIGHVOL"],
        trend_overrides={"LOWVOL": 0.01, "MIDVOL": 0.02, "HIGHVOL": 0.03},
    )
    histories = provider.get_price_history(["LOWVOL", "MIDVOL", "HIGHVOL"], lookback_days=120)
    allocations = VolatilityAllocator(cfg).allocate(
        [candidate("LOWVOL", 85), candidate("MIDVOL", 82), candidate("HIGHVOL", 80)],
        histories,
        total_budget=200.0,
    )

    assert round(sum(allocations.values()), 2) <= 200.0
    assert max(allocations.values()) <= 75.0
    assert set(allocations) == {"LOWVOL", "MIDVOL", "HIGHVOL"}


def test_pyportfolio_hrp_allocator_respects_budget_caps_and_regime():
    cfg = RunConfig(first_week_budget=200.0, max_position_dollars=75.0, target_positions=3)
    provider = SyntheticDataProvider(
        symbols=["TQQQ", "UPRO", "LABU"],
        trend_overrides={"TQQQ": 0.03, "UPRO": 0.02, "LABU": 0.01},
    )
    histories = provider.get_price_history(["TQQQ", "UPRO", "LABU"], lookback_days=180)
    regime = MarketRegime(label="strong", max_deployment=150.0)

    allocations = PyPortfolioHRPAllocator(cfg).allocate(
        [candidate("TQQQ", 90), candidate("UPRO", 84), candidate("LABU", 78)],
        histories,
        total_budget=200.0,
        regime=regime,
    )

    assert allocations
    assert round(sum(allocations.values()), 2) <= 150.0
    assert max(allocations.values()) <= 75.0
    assert set(allocations).issubset({"TQQQ", "UPRO", "LABU"})


def test_pyportfolio_hrp_allocator_falls_back_to_score_buckets(monkeypatch):
    cfg = RunConfig(first_week_budget=200.0, max_position_dollars=75.0, target_positions=3)
    provider = SyntheticDataProvider(symbols=["A", "B", "C"])
    histories = provider.get_price_history(["A", "B", "C"], lookback_days=120)
    regime = MarketRegime(label="strong", max_deployment=200.0)

    def broken_optimizer(self, selected, histories):
        raise RuntimeError("optimizer unavailable")

    monkeypatch.setattr(PyPortfolioHRPAllocator, "_optimize_weights", broken_optimizer)
    allocations = PyPortfolioHRPAllocator(cfg).allocate(
        [candidate("A", 90), candidate("B", 80), candidate("C", 72)],
        histories,
        total_budget=200.0,
        regime=regime,
    )

    assert allocations == {"A": 75.0, "B": 60.0, "C": 40.0}
