from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from stock_lab.models import CatalystRecord


class CatalystFeedError(ValueError):
    pass


class CatalystFeed:
    def __init__(self, records: dict[str, CatalystRecord]):
        self.records = records

    @classmethod
    def from_json(cls, path: Path) -> "CatalystFeed":
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            raise CatalystFeedError("Catalyst feed must be a JSON list")
        records: dict[str, CatalystRecord] = {}
        for raw in data:
            symbol, record = cls._parse_record(raw)
            existing = records.get(symbol)
            if existing is None or record.score() > existing.score():
                records[symbol] = record
        return cls(records)

    def records_by_symbol(self) -> dict[str, CatalystRecord]:
        return dict(self.records)

    def scores_by_symbol(self) -> dict[str, float]:
        return {symbol: record.score() for symbol, record in self.records.items()}

    @classmethod
    def _parse_record(cls, raw: Any) -> tuple[str, CatalystRecord]:
        if not isinstance(raw, dict):
            raise CatalystFeedError("Catalyst feed entries must be objects")
        symbol = str(raw.get("symbol", "")).strip().upper()
        if not symbol:
            raise CatalystFeedError("Catalyst feed entry missing symbol")
        confidence = cls._choice(symbol, raw, "source_confidence", {"high", "medium", "low"}, "medium")
        earnings_surprise = cls._choice(
            symbol,
            raw,
            "earnings_surprise",
            {"positive", "neutral", "unknown", "negative"},
            "unknown",
        )
        guidance_revision = cls._choice(
            symbol,
            raw,
            "guidance_revision",
            {"positive", "neutral", "unknown", "negative"},
            "unknown",
        )
        sector_strength = cls._choice(symbol, raw, "sector_strength", {"strong", "neutral", "weak"}, "neutral")
        age = cls._integer(symbol, raw, "catalyst_age_days", 999)
        if age < 0:
            raise CatalystFeedError(f"{symbol} catalyst_age_days must be non-negative")
        record = CatalystRecord(
            event_type=str(raw.get("event_type", "unknown")),
            earnings_surprise=earnings_surprise,
            guidance_revision=guidance_revision,
            analyst_revision_30d=cls._integer(symbol, raw, "analyst_revision_30d", 0),
            major_product_event=cls._boolean(symbol, raw, "major_product_event", False),
            sector_strength=sector_strength,
            catalyst_age_days=age,
            source_confidence=confidence,
            source_title=str(raw.get("source_title", "")),
            source_url=str(raw.get("source_url", "")),
        )
        return symbol, record

    @staticmethod
    def _choice(symbol: str, raw: dict[str, Any], field: str, allowed: set[str], default: str) -> str:
        value = str(raw.get(field, default))
        if value not in allowed:
            allowed_values = ", ".join(sorted(allowed))
            raise CatalystFeedError(f"{symbol} has invalid {field}: {value}; expected one of {allowed_values}")
        return value

    @staticmethod
    def _integer(symbol: str, raw: dict[str, Any], field: str, default: int) -> int:
        try:
            return int(raw.get(field, default))
        except (TypeError, ValueError) as exc:
            raise CatalystFeedError(f"{symbol} has invalid integer {field}") from exc

    @staticmethod
    def _boolean(symbol: str, raw: dict[str, Any], field: str, default: bool) -> bool:
        value = raw.get(field, default)
        if not isinstance(value, bool):
            raise CatalystFeedError(f"{symbol} has invalid boolean {field}")
        return value
