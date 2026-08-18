from stock_lab.models import CatalystRecord, ExitRules


def test_catalyst_record_scores_structured_inputs():
    strong = CatalystRecord(
        earnings_surprise="positive",
        guidance_revision="positive",
        analyst_revision_30d=4,
        major_product_event=True,
        sector_strength="strong",
        catalyst_age_days=6,
        source_confidence="high",
    )
    weak = CatalystRecord(
        earnings_surprise="negative",
        guidance_revision="negative",
        analyst_revision_30d=-3,
        major_product_event=False,
        sector_strength="weak",
        catalyst_age_days=45,
        source_confidence="low",
    )

    assert strong.score() >= 80
    assert weak.score() < 50


def test_exit_rules_are_numeric_and_agent_actionable():
    rules = ExitRules()

    assert rules.hard_stop_pct == -0.07
    assert rules.min_catalyst_score == 60.0
    assert rules.max_hold_days_without_gain == 10
    assert "hard stop" in rules.summary().lower()

