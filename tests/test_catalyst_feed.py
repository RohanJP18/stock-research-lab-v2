import json

import pytest

from stock_lab.catalyst_feed import CatalystFeed, CatalystFeedError
from stock_lab.models import CatalystRecord


def test_catalyst_feed_loads_records_by_symbol(tmp_path):
    path = tmp_path / "catalysts.json"
    path.write_text(
        json.dumps(
            [
                {
                    "symbol": "msft",
                    "event_type": "earnings",
                    "earnings_surprise": "positive",
                    "guidance_revision": "positive",
                    "analyst_revision_30d": 3,
                    "major_product_event": True,
                    "sector_strength": "strong",
                    "catalyst_age_days": 2,
                    "source_confidence": "high",
                    "source_title": "MSFT guide raised",
                    "source_url": "https://example.com/msft",
                }
            ]
        ),
        encoding="utf-8",
    )

    feed = CatalystFeed.from_json(path)

    assert set(feed.records_by_symbol()) == {"MSFT"}
    record = feed.records_by_symbol()["MSFT"]
    assert isinstance(record, CatalystRecord)
    assert record.event_type == "earnings"
    assert record.source_confidence == "high"
    assert feed.scores_by_symbol()["MSFT"] >= 80


def test_catalyst_feed_keeps_highest_scoring_record_per_symbol(tmp_path):
    path = tmp_path / "catalysts.json"
    path.write_text(
        json.dumps(
            [
                {"symbol": "NVDA", "source_confidence": "low", "catalyst_age_days": 50},
                {
                    "symbol": "NVDA",
                    "earnings_surprise": "positive",
                    "guidance_revision": "positive",
                    "sector_strength": "strong",
                    "catalyst_age_days": 3,
                    "source_confidence": "high",
                },
            ]
        ),
        encoding="utf-8",
    )

    record = CatalystFeed.from_json(path).records_by_symbol()["NVDA"]

    assert record.score() >= 80
    assert record.source_confidence == "high"


def test_catalyst_feed_rejects_invalid_records(tmp_path):
    path = tmp_path / "bad_catalysts.json"
    path.write_text(json.dumps([{"symbol": "", "source_confidence": "maybe"}]), encoding="utf-8")

    with pytest.raises(CatalystFeedError):
        CatalystFeed.from_json(path)


def test_catalyst_feed_rejects_invalid_categorical_values(tmp_path):
    path = tmp_path / "bad_catalysts.json"
    path.write_text(
        json.dumps([{"symbol": "NVDA", "sector_strength": "hot", "source_confidence": "high"}]),
        encoding="utf-8",
    )

    with pytest.raises(CatalystFeedError):
        CatalystFeed.from_json(path)


def test_catalyst_feed_rejects_string_booleans(tmp_path):
    path = tmp_path / "bad_catalysts.json"
    path.write_text(
        json.dumps([{"symbol": "NVDA", "major_product_event": "false", "source_confidence": "high"}]),
        encoding="utf-8",
    )

    with pytest.raises(CatalystFeedError):
        CatalystFeed.from_json(path)
