from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from importlib import metadata
from typing import Any

from stock_lab.data import PriceHistory
from stock_lab.trading_calendar import TradingCalendar


def build_run_audit(
    histories: PriceHistory,
    engine: str,
    allocation_model: str,
    config: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    data_ranges = {
        symbol: {
            "start": str(frame.index[0].date()),
            "end": str(frame.index[-1].date()),
            "rows": int(len(frame)),
        }
        for symbol, frame in histories.items()
        if len(frame) > 0
    }
    data_snapshot = _data_snapshot(histories)
    sanitized_config = _sanitize_config(config or {})
    audit = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "engine": engine,
        "allocation_model": allocation_model,
        "data_ranges": data_ranges,
        "config_fingerprint": stable_fingerprint(sanitized_config),
        "data_fingerprint": stable_fingerprint(data_snapshot),
        "run_fingerprint": stable_fingerprint(
            {
                "engine": engine,
                "allocation_model": allocation_model,
                "config": sanitized_config,
                "data": data_snapshot,
            },
            length=16,
        ),
        "market_session": TradingCalendar().session_state(),
        "package_versions": _package_versions(
            [
                "numpy",
                "pandas",
                "vectorbt",
                "PyPortfolioOpt",
                "yfinance",
                "pandas-market-calendars",
            ]
        ),
    }
    if extra:
        audit.update(extra)
    return audit


def stable_fingerprint(payload: Any, length: int = 16) -> str:
    raw = json.dumps(_canonicalize(payload), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:length]


def _canonicalize(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _canonicalize(inner) for key, inner in sorted(value.items(), key=lambda item: str(item[0]))}
    if isinstance(value, (list, tuple)):
        return [_canonicalize(item) for item in value]
    if isinstance(value, float):
        return round(value, 8)
    return value


def _sanitize_config(config: dict[str, Any]) -> dict[str, Any]:
    sanitized = dict(config)
    sanitized.pop("created_at", None)
    return sanitized


def _data_snapshot(histories: PriceHistory) -> dict[str, Any]:
    snapshot: dict[str, Any] = {}
    for symbol, frame in histories.items():
        if len(frame) == 0:
            continue
        close = frame["Close"].dropna().astype(float)
        volume = frame["Volume"].dropna().astype(float) if "Volume" in frame else None
        if close.empty:
            continue
        payload: dict[str, Any] = {
            "start": str(frame.index[0].date()),
            "end": str(frame.index[-1].date()),
            "rows": int(len(frame)),
            "first_close": round(float(close.iloc[0]), 6),
            "last_close": round(float(close.iloc[-1]), 6),
            "mean_close": round(float(close.mean()), 6),
        }
        if volume is not None and not volume.empty:
            payload["mean_volume"] = round(float(volume.mean()), 2)
        snapshot[symbol] = payload
    return snapshot


def _package_versions(packages: list[str]) -> dict[str, str]:
    versions: dict[str, str] = {}
    for package in packages:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = "not_installed"
    return versions
