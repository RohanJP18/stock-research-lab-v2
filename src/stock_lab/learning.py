from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Mapping

from stock_lab.signals import DEFAULT_WEIGHTS


@dataclass
class SignalWeightLearner:
    weights: Dict[str, float] = field(default_factory=lambda: DEFAULT_WEIGHTS.copy())
    learning_rate: float = 0.08
    freeze_min_trades: int = 50
    history: List[Dict[str, object]] = field(default_factory=list)

    def update(
        self,
        features: Mapping[str, float],
        realized_return: float,
        benchmark_return: float,
        max_drawdown: float,
    ) -> Dict[str, float]:
        self.record_outcome(features, realized_return, benchmark_return, max_drawdown)
        return self.weights

    def record_outcome(
        self,
        features: Mapping[str, float],
        realized_return: float,
        benchmark_return: float,
        max_drawdown: float,
    ) -> Dict[str, object]:
        reward = float(realized_return - benchmark_return + 0.5 * max_drawdown)
        mean_exposure = sum(float(features.get(name, 0.0)) for name in self.weights) / len(self.weights)
        suggested_weights = self.weights.copy()
        for name in self.weights:
            exposure = float(features.get(name, 0.0))
            relative_exposure = exposure - mean_exposure
            suggested_weights[name] = max(
                0.01,
                suggested_weights[name] + self.learning_rate * reward * relative_exposure,
            )

        suggested_weights = self._normalized(suggested_weights)
        eligible_for_promotion = len(self.history) + 1 >= self.freeze_min_trades
        self.history.append(
            {
                "features": dict(features),
                "realized_return": realized_return,
                "benchmark_return": benchmark_return,
                "max_drawdown": max_drawdown,
                "reward": reward,
                "weights": self.weights.copy(),
                "suggested_weights": suggested_weights,
                "eligible_for_promotion": eligible_for_promotion,
            }
        )
        return {
            "reward": reward,
            "suggested_weights": suggested_weights,
            "eligible_for_promotion": eligible_for_promotion,
        }

    def promote_latest(self, human_accepted: bool) -> bool:
        if not human_accepted or not self.history:
            return False
        latest = self.history[-1]
        if not latest.get("eligible_for_promotion"):
            return False
        if not latest.get("offline_backtest_passed") or not latest.get("walk_forward_passed"):
            latest["promotion_blocker"] = "offline and walk-forward review must pass"
            return False
        self.weights = dict(latest["suggested_weights"])
        self._normalize()
        latest["promoted"] = True
        latest["weights"] = self.weights.copy()
        return True

    def review_latest(
        self,
        offline_backtest_passed: bool,
        walk_forward_passed: bool,
        notes: str = "",
    ) -> Dict[str, object]:
        if not self.history:
            raise ValueError("No learning history to review")
        latest = self.history[-1]
        latest["offline_backtest_passed"] = bool(offline_backtest_passed)
        latest["walk_forward_passed"] = bool(walk_forward_passed)
        latest["review_notes"] = notes
        if latest["offline_backtest_passed"] and latest["walk_forward_passed"]:
            latest.pop("promotion_blocker", None)
        else:
            latest["promotion_blocker"] = "offline and walk-forward review must pass"
        return latest

    def _normalize(self) -> None:
        self.weights = self._normalized(self.weights)

    def _normalized(self, weights: Mapping[str, float]) -> Dict[str, float]:
        total = sum(weights.values())
        if total <= 0:
            return DEFAULT_WEIGHTS.copy()
        return {name: float(value) / total for name, value in weights.items()}

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "weights": self.weights,
                    "learning_rate": self.learning_rate,
                    "freeze_min_trades": self.freeze_min_trades,
                    "history": self.history,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Path) -> "SignalWeightLearner":
        data = json.loads(path.read_text(encoding="utf-8"))
        learner = cls(
            weights={name: float(value) for name, value in data.get("weights", DEFAULT_WEIGHTS).items()},
            learning_rate=float(data.get("learning_rate", 0.08)),
            freeze_min_trades=int(data.get("freeze_min_trades", 50)),
            history=list(data.get("history", [])),
        )
        learner._normalize()
        return learner
