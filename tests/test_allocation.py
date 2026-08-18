from stock_lab.allocation import VolatilityAllocator
from stock_lab.data import SyntheticDataProvider
from stock_lab.models import CandidateScore, RunConfig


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

