from __future__ import annotations

import argparse
from pathlib import Path

from stock_lab.data import SyntheticDataProvider, YFinanceDataProvider
from stock_lab.engine import StockResearchEngine
from stock_lab.learning import SignalWeightLearner
from stock_lab.models import PortfolioSnapshot, RunConfig
from stock_lab.report import render_markdown_report


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Stock Research Lab V2.")
    parser.add_argument("--synthetic", action="store_true", help="Use deterministic synthetic data.")
    parser.add_argument("--live", action="store_true", help="Use yfinance live market history.")
    parser.add_argument("--output", default="outputs/latest_run.json")
    parser.add_argument("--symbols", default="")
    parser.add_argument("--account-value", type=float, default=1010.0)
    parser.add_argument("--buying-power", type=float, default=1010.0)
    parser.add_argument("--cash", type=float, default=1010.0)
    parser.add_argument("--first-week-budget", type=float, default=200.0)
    parser.add_argument("--learning-state", default="")
    args = parser.parse_args()

    symbols = [item.strip().upper() for item in args.symbols.split(",") if item.strip()]
    config = RunConfig(
        universe=symbols or RunConfig().universe,
        first_week_budget=args.first_week_budget,
    )

    if args.live:
        provider = YFinanceDataProvider()
    else:
        provider = SyntheticDataProvider(
            symbols=config.universe,
            trend_overrides={
                "NVDA": 0.030,
                "MSFT": 0.020,
                "ANET": 0.018,
                "QQQ": 0.014,
                "SPY": 0.010,
                "AAPL": 0.004,
                "META": 0.002,
                "GOOGL": -0.002,
                "AMD": -0.010,
            },
        )

    learner = (
        SignalWeightLearner.load(Path(args.learning_state))
        if args.learning_state and Path(args.learning_state).exists()
        else SignalWeightLearner()
    )
    engine = StockResearchEngine(config, provider, learner=learner)
    report = engine.run(
        portfolio=PortfolioSnapshot(
            account_value=args.account_value,
            buying_power=args.buying_power,
            cash=args.cash,
        ),
        output_path=Path(args.output),
    )
    markdown_path = Path(args.output).with_suffix(".md")
    markdown_path.write_text(render_markdown_report(report), encoding="utf-8")
    if args.learning_state:
        learner.save(Path(args.learning_state))

    print(f"Candidates: {len(report.candidates)}")
    print(f"Proposals: {len(report.proposals)}")
    print(report.execution_approval_phrase)
    print(f"Markdown: {markdown_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
