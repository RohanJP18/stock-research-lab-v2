from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable

import numpy as np
import pandas as pd

from stock_lab.data import PriceHistory
from stock_lab.models import CandidateScore, MarketRegime, RunConfig


@dataclass
class VolatilityAllocator:
    config: RunConfig

    def allocate(
        self,
        candidates: Iterable[CandidateScore],
        histories: PriceHistory,
        total_budget: float,
    ) -> Dict[str, float]:
        selected = list(candidates)[: self.config.target_positions]
        if not selected or total_budget <= 0:
            return {}

        raw_weights: Dict[str, float] = {}
        for candidate in selected:
            returns = histories[candidate.symbol]["Close"].pct_change().dropna().tail(60)
            vol = float(returns.std() * np.sqrt(252)) if len(returns) else 1.0
            raw_weights[candidate.symbol] = max(0.01, candidate.score / 100.0) / max(vol, 0.05)

        total_weight = sum(raw_weights.values())
        allocations = {
            symbol: min(self.config.max_position_dollars, total_budget * weight / total_weight)
            for symbol, weight in raw_weights.items()
        }

        remaining = total_budget - sum(allocations.values())
        uncapped = [symbol for symbol, amount in allocations.items() if amount < self.config.max_position_dollars]
        while remaining > 0.01 and uncapped:
            add_each = remaining / len(uncapped)
            next_uncapped = []
            spent = 0.0
            for symbol in uncapped:
                room = self.config.max_position_dollars - allocations[symbol]
                add = min(room, add_each)
                allocations[symbol] += add
                spent += add
                if allocations[symbol] < self.config.max_position_dollars - 0.01:
                    next_uncapped.append(symbol)
            if spent <= 0.0:
                break
            remaining -= spent
            uncapped = next_uncapped

        return {symbol: round(amount, 2) for symbol, amount in allocations.items()}


@dataclass
class ScoreBucketAllocator:
    config: RunConfig

    def allocate(
        self,
        candidates: Iterable[CandidateScore],
        total_budget: float,
        regime: MarketRegime,
    ) -> Dict[str, float]:
        if regime.label == "risk_off" or regime.max_deployment <= 0 or total_budget <= 0:
            return {}

        deployable = min(total_budget, regime.max_deployment)
        allocations: Dict[str, float] = {}
        sector_exposure: Dict[str, float] = {}
        correlated_exposure: Dict[str, float] = {}
        sector_cap = deployable * self.config.max_sector_exposure_pct
        correlated_cap = deployable * self.config.max_correlated_exposure_pct

        for candidate in candidates:
            if candidate.score < self.config.min_score:
                continue
            target = self._bucket_size(candidate.score)
            if target <= 0:
                continue
            remaining_budget = deployable - sum(allocations.values())
            if remaining_budget <= 0.01:
                break

            sector = candidate.sector if candidate.sector != "Unknown" else candidate.symbol
            group = (
                candidate.correlation_group
                if candidate.correlation_group != "Unknown"
                else f"{sector}:{candidate.symbol}"
            )
            sector_room = sector_cap - sector_exposure.get(sector, 0.0)
            group_room = correlated_cap - correlated_exposure.get(group, 0.0)
            amount = min(target, self.config.max_position_dollars, remaining_budget, sector_room, group_room)
            amount = round(max(0.0, amount), 2)
            if amount <= 0.0:
                continue

            allocations[candidate.symbol] = amount
            sector_exposure[sector] = sector_exposure.get(sector, 0.0) + amount
            correlated_exposure[group] = correlated_exposure.get(group, 0.0) + amount

        return allocations

    def _bucket_size(self, score: float) -> float:
        if score >= 85:
            return 75.0
        if score >= 75:
            return 60.0
        if score >= 70:
            return 40.0
        return 0.0


@dataclass
class PyPortfolioHRPAllocator:
    config: RunConfig

    def allocate(
        self,
        candidates: Iterable[CandidateScore],
        histories: PriceHistory,
        total_budget: float,
        regime: MarketRegime,
    ) -> Dict[str, float]:
        selected = [
            candidate
            for candidate in candidates
            if candidate.score >= self.config.min_score
        ][: self.config.target_positions]
        if not selected or regime.label == "risk_off" or regime.max_deployment <= 0 or total_budget <= 0:
            return {}

        try:
            weights = self._optimize_weights(selected, histories)
        except Exception:
            return ScoreBucketAllocator(self.config).allocate(selected, total_budget, regime)

        deployable = min(total_budget, regime.max_deployment)
        allocations: Dict[str, float] = {}
        sector_exposure: Dict[str, float] = {}
        correlated_exposure: Dict[str, float] = {}
        sector_cap = deployable * self.config.max_sector_exposure_pct
        correlated_cap = deployable * self.config.max_correlated_exposure_pct

        for candidate in selected:
            weight = max(0.0, float(weights.get(candidate.symbol, 0.0)))
            if weight <= 0.0:
                continue
            sector = candidate.sector if candidate.sector != "Unknown" else candidate.symbol
            group = (
                candidate.correlation_group
                if candidate.correlation_group != "Unknown"
                else f"{sector}:{candidate.symbol}"
            )
            sector_room = sector_cap - sector_exposure.get(sector, 0.0)
            group_room = correlated_cap - correlated_exposure.get(group, 0.0)
            amount = min(deployable * weight, self.config.max_position_dollars, sector_room, group_room)
            amount = round(max(0.0, amount), 2)
            if amount <= 0.0:
                continue
            allocations[candidate.symbol] = amount
            sector_exposure[sector] = sector_exposure.get(sector, 0.0) + amount
            correlated_exposure[group] = correlated_exposure.get(group, 0.0) + amount

        return allocations

    def _optimize_weights(
        self,
        selected: list[CandidateScore],
        histories: PriceHistory,
    ) -> Dict[str, float]:
        from pypfopt.hierarchical_portfolio import HRPOpt

        prices = {
            candidate.symbol: histories[candidate.symbol]["Close"].dropna().astype(float)
            for candidate in selected
            if candidate.symbol in histories
        }
        if len(prices) < 2:
            return {selected[0].symbol: 1.0} if selected else {}
        price_frame = np.log(pd.DataFrame(prices)).diff().dropna()
        if price_frame.empty:
            raise RuntimeError("Not enough return history for HRP allocation")
        optimizer = HRPOpt(price_frame)
        weights = optimizer.optimize()
        return {symbol: float(weight) for symbol, weight in weights.items()}
