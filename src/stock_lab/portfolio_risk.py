from __future__ import annotations

from typing import Any

import pandas as pd

from stock_lab.data import PriceHistory
from stock_lab.models import PortfolioSnapshot, ProposedOrder


def build_portfolio_risk_summary(
    proposals: list[ProposedOrder],
    portfolio: PortfolioSnapshot,
    histories: PriceHistory,
) -> dict[str, Any]:
    total_deployment = round(sum(order.dollar_amount for order in proposals), 2)
    sector_exposure = _exposure_by(proposals, "sector")
    group_exposure = _exposure_by(proposals, "correlation_group")
    existing_position_value = round(sum(max(0.0, position.market_value) for position in portfolio.positions), 2)
    existing_sector_exposure = _position_exposure_by(portfolio, "sector")
    existing_group_exposure = _position_exposure_by(portfolio, "correlation_group")
    combined_sector_exposure = _combine_exposures(existing_sector_exposure, sector_exposure)
    combined_group_exposure = _combine_exposures(existing_group_exposure, group_exposure)
    max_single = max((order.dollar_amount for order in proposals), default=0.0)
    max_pairwise = _max_pairwise_correlation([order.symbol for order in proposals], histories)
    stress_base_value = round(total_deployment + existing_position_value, 2)
    stress_tests = _stress_tests(stress_base_value, portfolio)
    worst_stress = _worst_stress(stress_tests)
    flags = _risk_flags(
        total_deployment,
        portfolio,
        max_single,
        max_pairwise,
        worst_stress,
        sector_exposure,
        group_exposure,
        combined_sector_exposure,
        combined_group_exposure,
    )

    return {
        "total_deployment": total_deployment,
        "existing_position_value": existing_position_value,
        "stress_base_value": stress_base_value,
        "stress_base_includes_existing_positions": existing_position_value > 0.0,
        "deployment_pct_account": _safe_ratio(total_deployment, portfolio.account_value),
        "cash_after_deployment": round(portfolio.cash - total_deployment, 2),
        "buying_power_after_deployment": round(portfolio.buying_power - total_deployment, 2),
        "max_single_position_pct_deployed": _safe_ratio(max_single, total_deployment),
        "sector_exposure": sector_exposure,
        "correlation_group_exposure": group_exposure,
        "existing_sector_exposure": existing_sector_exposure,
        "existing_correlation_group_exposure": existing_group_exposure,
        "combined_sector_exposure": combined_sector_exposure,
        "combined_correlation_group_exposure": combined_group_exposure,
        "max_pairwise_correlation": max_pairwise,
        "stress_tests": stress_tests,
        "worst_stress": worst_stress,
        "risk_flags": flags,
    }


def _exposure_by(proposals: list[ProposedOrder], field: str) -> dict[str, float]:
    exposure: dict[str, float] = {}
    for order in proposals:
        key = str(getattr(order, field) or "Unknown")
        exposure[key] = round(exposure.get(key, 0.0) + order.dollar_amount, 2)
    return exposure


def _position_exposure_by(portfolio: PortfolioSnapshot, field: str) -> dict[str, float]:
    exposure: dict[str, float] = {}
    for position in portfolio.positions:
        amount = max(0.0, float(position.market_value))
        if amount <= 0.0:
            continue
        key = str(getattr(position, field) or "Unknown")
        exposure[key] = round(exposure.get(key, 0.0) + amount, 2)
    return exposure


def _combine_exposures(left: dict[str, float], right: dict[str, float]) -> dict[str, float]:
    combined = dict(left)
    for key, amount in right.items():
        combined[key] = round(combined.get(key, 0.0) + amount, 2)
    return combined


def _max_pairwise_correlation(symbols: list[str], histories: PriceHistory) -> float:
    unique_symbols = [symbol for idx, symbol in enumerate(symbols) if symbol not in symbols[:idx]]
    if len(unique_symbols) < 2:
        return 0.0
    returns = {}
    for symbol in unique_symbols:
        frame = histories.get(symbol)
        if frame is None or "Close" not in frame:
            continue
        returns[symbol] = frame["Close"].astype(float).pct_change().dropna()
    if len(returns) < 2:
        return 0.0
    corr = pd.DataFrame(returns).corr().abs()
    values = []
    for row_idx, row_symbol in enumerate(corr.index):
        for col_idx, col_symbol in enumerate(corr.columns):
            if col_idx <= row_idx:
                continue
            value = corr.loc[row_symbol, col_symbol]
            if pd.notna(value):
                values.append(float(value))
    return round(max(values, default=0.0), 4)


def _risk_flags(
    total_deployment: float,
    portfolio: PortfolioSnapshot,
    max_single: float,
    max_pairwise_correlation: float,
    worst_stress: dict[str, float | str],
    proposed_sector_exposure: dict[str, float],
    proposed_group_exposure: dict[str, float],
    combined_sector_exposure: dict[str, float],
    combined_group_exposure: dict[str, float],
) -> list[str]:
    flags: list[str] = []
    if _safe_ratio(total_deployment, portfolio.account_value) > 0.25:
        flags.append("deployment:gt_25pct_account")
    if _safe_ratio(max_single, total_deployment) > 0.40:
        flags.append("concentration:single_position_gt_40pct_deployed")
    if max_pairwise_correlation > 0.85:
        flags.append("correlation:max_pairwise_gt_0.85")
    if abs(float(worst_stress.get("estimated_account_impact_pct", 0.0))) > 0.03:
        flags.append("stress:worst_case_gt_3pct_account")
    for sector in proposed_sector_exposure:
        if _safe_ratio(combined_sector_exposure.get(sector, 0.0), portfolio.account_value) > 0.40:
            flags.append("sector:combined_gt_40pct_account")
            break
    for group in proposed_group_exposure:
        if _safe_ratio(combined_group_exposure.get(group, 0.0), portfolio.account_value) > 0.50:
            flags.append("correlation:combined_gt_50pct_account")
            break
    return flags


def _stress_tests(stress_base_value: float, portfolio: PortfolioSnapshot) -> dict[str, dict[str, float]]:
    scenarios = {
        "market_shock_-5pct": -0.05,
        "volatility_shock_-8pct": -0.08,
        "leveraged_gap_-12pct": -0.12,
    }
    return {
        name: {
            "shock_pct": shock,
            "stress_base_value": round(stress_base_value, 2),
            "estimated_pnl": round(stress_base_value * shock, 2),
            "estimated_account_impact_pct": _safe_ratio(stress_base_value * shock, portfolio.account_value),
        }
        for name, shock in scenarios.items()
    }


def _worst_stress(stress_tests: dict[str, dict[str, float]]) -> dict[str, float | str]:
    if not stress_tests:
        return {"scenario": "none", "estimated_pnl": 0.0, "estimated_account_impact_pct": 0.0}
    scenario, values = min(stress_tests.items(), key=lambda item: item[1]["estimated_pnl"])
    return {
        "scenario": scenario,
        "estimated_pnl": values["estimated_pnl"],
        "estimated_account_impact_pct": values["estimated_account_impact_pct"],
    }


def _safe_ratio(numerator: float, denominator: float) -> float:
    if denominator <= 0:
        return 0.0
    return round(float(numerator) / float(denominator), 4)
