from stock_lab.learning import SignalWeightLearner


def test_learning_suggests_weights_without_changing_production_weights():
    learner = SignalWeightLearner()
    before = learner.weights.copy()

    suggestion = learner.record_outcome(
        features={
            "momentum": 0.9,
            "catalyst": 0.8,
            "quality": 0.7,
            "technical": 0.8,
            "regime_fit": 0.6,
            "risk_liquidity": 0.5,
        },
        realized_return=0.04,
        benchmark_return=0.01,
        max_drawdown=-0.01,
    )

    assert abs(sum(learner.weights.values()) - 1.0) < 1e-9
    assert learner.weights == before
    assert suggestion["suggested_weights"]["momentum"] > before["momentum"]
    assert learner.history[-1]["reward"] > 0


def test_learning_penalizes_drawdown():
    learner = SignalWeightLearner()
    learner.record_outcome(
        features={
            "momentum": 0.9,
            "catalyst": 0.2,
            "quality": 0.7,
            "technical": 0.8,
            "regime_fit": 0.6,
            "risk_liquidity": 0.5,
        },
        realized_return=-0.06,
        benchmark_return=0.0,
        max_drawdown=-0.09,
    )

    assert learner.history[-1]["reward"] < 0


def test_learning_state_persists_to_disk(tmp_path):
    path = tmp_path / "learner.json"
    learner = SignalWeightLearner()
    learner.record_outcome(
        features={
            "momentum": 0.9,
            "catalyst": 0.8,
            "quality": 0.7,
            "technical": 0.8,
            "regime_fit": 0.6,
            "risk_liquidity": 0.5,
        },
        realized_return=0.04,
        benchmark_return=0.01,
        max_drawdown=-0.01,
    )
    learner.save(path)

    loaded = SignalWeightLearner.load(path)

    assert loaded.weights == learner.weights
    assert loaded.history == learner.history
