from stock_lab.learning import SignalWeightLearner


def test_shadow_learning_does_not_change_production_weights_before_freeze_window():
    learner = SignalWeightLearner(freeze_min_trades=50)
    before = learner.weights.copy()

    suggestion = learner.record_outcome(
        features={
            "momentum": 0.9,
            "catalyst": 0.2,
            "quality": 0.7,
            "technical": 0.8,
            "regime_fit": 0.6,
            "risk_liquidity": 0.5,
        },
        realized_return=-0.05,
        benchmark_return=0.0,
        max_drawdown=-0.08,
    )

    assert learner.weights == before
    assert suggestion["eligible_for_promotion"] is False
    assert learner.history[-1]["suggested_weights"] != before


def test_shadow_learning_requires_human_acceptance_and_trade_count_to_promote():
    learner = SignalWeightLearner(freeze_min_trades=2)
    before = learner.weights.copy()
    features = {
        "momentum": 0.9,
        "catalyst": 0.8,
        "quality": 0.7,
        "technical": 0.8,
        "regime_fit": 0.6,
        "risk_liquidity": 0.5,
    }
    learner.record_outcome(features, realized_return=0.03, benchmark_return=0.0, max_drawdown=-0.01)
    learner.record_outcome(features, realized_return=0.04, benchmark_return=0.0, max_drawdown=-0.01)

    assert learner.promote_latest(human_accepted=False) is False
    assert learner.weights == before
    assert learner.promote_latest(human_accepted=True) is False
    assert learner.weights == before
    learner.review_latest(offline_backtest_passed=True, walk_forward_passed=True, notes="reviewed")
    assert learner.promote_latest(human_accepted=True) is True
    assert learner.weights != before


def test_shadow_learning_requires_review_evidence_before_promotion():
    learner = SignalWeightLearner(freeze_min_trades=1)
    features = {
        "momentum": 0.9,
        "catalyst": 0.8,
        "quality": 0.7,
        "technical": 0.8,
        "regime_fit": 0.6,
        "risk_liquidity": 0.5,
    }
    learner.record_outcome(features, realized_return=0.04, benchmark_return=0.0, max_drawdown=-0.01)

    learner.review_latest(offline_backtest_passed=True, walk_forward_passed=False)

    assert learner.promote_latest(human_accepted=True) is False
    assert learner.history[-1]["promotion_blocker"] == "offline and walk-forward review must pass"
