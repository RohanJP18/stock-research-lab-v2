from stock_lab.allocation import ScoreBucketAllocator
from stock_lab.models import CandidateScore, MarketRegime, RunConfig


def candidate(symbol, score, sector="Technology", group="ai_infra"):
    return CandidateScore(
        symbol=symbol,
        score=score,
        momentum=score,
        catalyst=75,
        quality=75,
        technical=75,
        regime_fit=75,
        risk_liquidity=75,
        thesis="thesis",
        invalidation="invalidation",
        exit_plan="exit",
        sector=sector,
        correlation_group=group,
    )


def test_score_bucket_allocator_uses_simple_v1_sizes():
    allocator = ScoreBucketAllocator(RunConfig())
    regime = MarketRegime(label="strong", max_deployment=200.0)
    allocations = allocator.allocate(
        [
            candidate("A", 90, sector="Technology", group="a"),
            candidate("B", 80, sector="Healthcare", group="b"),
            candidate("C", 72, sector="Industrials", group="c"),
            candidate("D", 69, sector="Energy", group="d"),
        ],
        total_budget=200.0,
        regime=regime,
    )

    assert allocations == {"A": 75.0, "B": 60.0, "C": 40.0}


def test_score_bucket_allocator_blocks_risk_off_regime():
    allocator = ScoreBucketAllocator(RunConfig())
    regime = MarketRegime(label="risk_off", max_deployment=0.0)

    assert allocator.allocate([candidate("A", 95)], total_budget=200.0, regime=regime) == {}


def test_score_bucket_allocator_respects_regime_cap_and_sector_cap():
    cfg = RunConfig(max_sector_exposure_pct=0.40)
    allocator = ScoreBucketAllocator(cfg)
    regime = MarketRegime(label="neutral", max_deployment=140.0)
    allocations = allocator.allocate(
        [
            candidate("MSFT", 90, sector="Technology", group="software"),
            candidate("ANET", 88, sector="Technology", group="networking"),
            candidate("SPY", 80, sector="Diversified", group="broad_market"),
        ],
        total_budget=200.0,
        regime=regime,
    )

    assert round(sum(allocations.values()), 2) <= 140.0
    assert round(allocations.get("MSFT", 0.0) + allocations.get("ANET", 0.0), 2) <= 56.0
