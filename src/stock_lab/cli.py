from __future__ import annotations

import argparse
import json
from pathlib import Path

from stock_lab.data import CachedDataProvider, SyntheticDataProvider, YFinanceDataProvider
from stock_lab.decision_ledger import DecisionLedger
from stock_lab.discovery import DEFAULT_DISCOVERY_SYMBOLS, DiscoveryConfig, MarketDiscoveryFunnel
from stock_lab.engine import StockResearchEngine
from stock_lab.learning import SignalWeightLearner
from stock_lab.leveraged import LeveragedETFConfig, LeveragedTacticalEngine
from stock_lab.models import PortfolioPosition, PortfolioSnapshot, RunConfig
from stock_lab.report import render_markdown_report
from stock_lab.trading_calendar import TradingCalendar
from stock_lab.universe import ListedEquityUniverseProvider


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Stock Research Lab V2.")
    parser.add_argument("--synthetic", action="store_true", help="Use deterministic synthetic data.")
    parser.add_argument("--live", action="store_true", help="Use yfinance live market history.")
    parser.add_argument(
        "--full-market",
        action="store_true",
        help="Scan the active US exchange-listed equity universe before the research pipeline.",
    )
    parser.add_argument(
        "--universe-output",
        default="",
        help="Write the fetched full-market universe snapshot to this JSON path.",
    )
    parser.add_argument("--output", default="outputs/latest_run.json")
    parser.add_argument("--symbols", default="")
    parser.add_argument(
        "--discover",
        action="store_true",
        help="Run the broad discovery funnel before the normal research and risk pipeline.",
    )
    parser.add_argument(
        "--discovery-symbols",
        default="",
        help="Comma-separated candidate pool for discovery. If omitted, the built-in liquid/thematic seed pool is used.",
    )
    parser.add_argument("--max-discovered-symbols", type=int, default=30)
    parser.add_argument("--discovery-output", default="")
    parser.add_argument(
        "--previous-universe",
        default="",
        help="Comma-separated prior universe used by the missed-move audit.",
    )
    parser.add_argument("--account-value", type=float, default=1010.0)
    parser.add_argument("--buying-power", type=float, default=1010.0)
    parser.add_argument("--cash", type=float, default=1010.0)
    parser.add_argument("--first-week-budget", type=float, default=200.0)
    parser.add_argument("--lookback-days", type=int, default=180)
    parser.add_argument("--allocation-model", choices=["score_bucket", "hrp"], default="score_bucket")
    parser.add_argument("--learning-state", default="")
    parser.add_argument("--decision-ledger", default="", help="Path to append-only decision ledger JSON.")
    parser.add_argument("--verify-report", default="", help="Verify a saved report JSON against --decision-ledger.")
    parser.add_argument("--trade-journal", default="")
    parser.add_argument(
        "--positions-file",
        default="",
        help="Path to JSON list of current positions with symbol, market_value, sector, and correlation_group.",
    )
    parser.add_argument(
        "--catalyst-feed",
        default="",
        help="Path to a JSON list of structured catalyst/event records.",
    )
    parser.add_argument("--leveraged", action="store_true", help="Run the leveraged ETF tactical sleeve.")
    parser.add_argument(
        "--event-symbols",
        default="",
        help="Comma-separated leveraged ETF symbols receiving an event-catalyst boost.",
    )
    parser.add_argument(
        "--allow-weak-leverage",
        action="store_true",
        help="Allow small leveraged ETF proposals in weak regimes. Default blocks new long leverage.",
    )
    args = parser.parse_args()

    discovery_enabled = args.discover or args.full_market
    if args.full_market and not args.live:
        parser.error("--full-market requires --live")
    if args.full_market and args.leveraged:
        parser.error("--full-market is only supported for the normal stock engine")

    if args.verify_report:
        if not args.decision_ledger:
            parser.error("--verify-report requires --decision-ledger")
        entry = DecisionLedger(Path(args.decision_ledger)).verify_report_file(Path(args.verify_report))
        print(f"Verified decision hash: {entry['decision_hash']}")
        print(f"Run fingerprint: {entry['run_fingerprint']}")
        return 0

    symbols = [item.strip().upper() for item in args.symbols.split(",") if item.strip()]
    discovery_symbols = [item.strip().upper() for item in args.discovery_symbols.split(",") if item.strip()]
    previous_universe = [item.strip().upper() for item in args.previous_universe.split(",") if item.strip()]
    event_symbols = [item.strip().upper() for item in args.event_symbols.split(",") if item.strip()]
    catalyst_feed_path = Path(args.catalyst_feed) if args.catalyst_feed else None
    positions = _load_positions(Path(args.positions_file)) if args.positions_file else []
    position_symbols = [position.symbol for position in positions]

    universe_snapshot = None
    universe_symbols: list[str] = []
    if args.full_market:
        universe_snapshot = ListedEquityUniverseProvider().fetch()
        universe_symbols = universe_snapshot.symbols
        universe_path = Path(args.universe_output) if args.universe_output else Path(args.output).with_suffix(".universe.json")
        universe_path.parent.mkdir(parents=True, exist_ok=True)
        universe_path.write_text(json.dumps(universe_snapshot.to_dict(), indent=2), encoding="utf-8")
        print(f"Full-market universe: {len(universe_symbols)} symbols")
        print(f"Universe snapshot: {universe_path}")

    if discovery_enabled:
        if args.max_discovered_symbols < 1:
            parser.error("--max-discovered-symbols must be positive")
        if args.full_market:
            discovery_pool = universe_symbols
        elif discovery_symbols:
            discovery_pool = discovery_symbols
        elif args.leveraged:
            discovery_pool = symbols or LeveragedETFConfig().universe
        else:
            discovery_pool = list(DEFAULT_DISCOVERY_SYMBOLS)
        discovery_pool = _unique_symbols(discovery_pool + symbols + position_symbols + [RunConfig().benchmark_symbol])
    else:
        discovery_pool = []

    if args.live:
        live_provider = YFinanceDataProvider()
        if args.full_market:
            live_provider.threads = 8
        provider = CachedDataProvider(live_provider) if discovery_enabled else live_provider
    else:
        synthetic_symbols = discovery_pool if discovery_enabled else (symbols or (LeveragedETFConfig().universe if args.leveraged else RunConfig().universe))
        if args.leveraged:
            synthetic_symbols = ["QQQ", "SPY"] + [symbol for symbol in synthetic_symbols if symbol not in {"QQQ", "SPY"}]
        provider = SyntheticDataProvider(
            symbols=synthetic_symbols,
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
                "TQQQ": 0.018,
                "UPRO": 0.014,
                "SPXL": 0.014,
                "SOXL": -0.018,
            },
        )

    discovery_summary = None
    discovered_symbols = symbols
    if discovery_enabled:
        discovery_histories = provider.get_price_history(
            discovery_pool,
            lookback_days=max(args.lookback_days, DiscoveryConfig().min_history_rows + 20),
        )
        funnel = MarketDiscoveryFunnel(benchmark_symbol=RunConfig().benchmark_symbol)
        required_latest = TradingCalendar().session_state().get("last_completed_session")
        discovery_report = funnel.discover(
            discovery_histories,
            anchor_symbols=symbols,
            current_holdings=position_symbols,
            previous_universe=previous_universe or symbols,
            required_latest=required_latest if args.live else None,
        )
        discovered_symbols = (
            [candidate.symbol for candidate in discovery_report.candidates]
            if args.full_market
            else discovery_report.selected_symbols
        )
        if not discovered_symbols:
            raise ValueError("Discovery produced no usable symbols; no research run was executed.")
        discovery_summary = discovery_report.to_dict()
        if universe_snapshot is not None:
            provider_failures = sorted(set(universe_symbols).difference(discovery_histories))
            discovery_summary["universe_scan"] = {
                "source": "Nasdaq Trader symbol directories",
                "requested_symbols": len(universe_symbols),
                "histories_returned": len(discovery_histories),
                "usable_symbols": len(discovery_report.candidates),
                "provider_failure_count": len(provider_failures),
                "provider_failures": provider_failures,
                "excluded_non_equity_count": universe_snapshot.excluded_count,
                "snapshot_path": str(universe_path),
            }
        discovery_path = Path(args.discovery_output) if args.discovery_output else Path(args.output).with_suffix(".discovery.json")
        discovery_path.parent.mkdir(parents=True, exist_ok=True)
        discovery_path.write_text(json.dumps(discovery_summary, indent=2), encoding="utf-8")
        print(f"Discovery shortlist: {', '.join(discovered_symbols)}")
        print(f"Discovery report: {discovery_path}")

    run_symbols = discovered_symbols if discovery_enabled else symbols

    if args.leveraged:
        config = LeveragedETFConfig(
            universe=run_symbols or LeveragedETFConfig().universe,
            max_total_deployment=args.first_week_budget,
            lookback_days=args.lookback_days,
            event_scores={symbol: 78.0 for symbol in event_symbols},
            allow_weak_regime=args.allow_weak_leverage,
            require_fresh_data=args.live,
        )
        engine = LeveragedTacticalEngine(
            config,
            provider,
            trade_journal_path=Path(args.trade_journal) if args.trade_journal else None,
            catalyst_feed_path=catalyst_feed_path,
        )
    else:
        config = RunConfig(
            universe=run_symbols or RunConfig().universe,
            first_week_budget=args.first_week_budget,
            lookback_days=args.lookback_days,
            allocation_model=args.allocation_model,
            require_fresh_data=args.live,
        )
        learner = (
            SignalWeightLearner.load(Path(args.learning_state))
            if args.learning_state and Path(args.learning_state).exists()
            else SignalWeightLearner()
        )
        engine = StockResearchEngine(
            config,
            provider,
            learner=learner,
            trade_journal_path=Path(args.trade_journal) if args.trade_journal else None,
            catalyst_feed_path=catalyst_feed_path,
        )

    report = engine.run(
        portfolio=PortfolioSnapshot(
            account_value=args.account_value,
            buying_power=args.buying_power,
            cash=args.cash,
            positions=positions,
        ),
        output_path=Path(args.output),
        discovery_summary=discovery_summary,
    )
    markdown_path = Path(args.output).with_suffix(".md")
    markdown_path.write_text(render_markdown_report(report), encoding="utf-8")
    if args.decision_ledger:
        decision_entry = DecisionLedger(Path(args.decision_ledger)).record_report(
            report,
            run_label="leveraged" if args.leveraged else "stock",
        )
        print(f"Decision hash: {decision_entry['decision_hash']}")
        print(f"Decision ledger: {args.decision_ledger}")
    if not args.leveraged and args.learning_state:
        learner.save(Path(args.learning_state))

    print(f"Candidates: {len(report.candidates)}")
    print(f"Proposals: {len(report.proposals)}")
    print(report.execution_approval_phrase)
    print(f"Markdown: {markdown_path}")
    return 0


def _load_positions(path: Path) -> list[PortfolioPosition]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("Positions file must be a JSON list")
    positions: list[PortfolioPosition] = []
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError("Position entries must be objects")
        symbol = str(item.get("symbol", "")).strip().upper()
        if not symbol:
            raise ValueError("Position entry missing symbol")
        market_value = float(item.get("market_value", 0.0))
        if market_value < 0:
            raise ValueError(f"{symbol} market_value must be non-negative")
        positions.append(
            PortfolioPosition(
                symbol=symbol,
                market_value=market_value,
                sector=str(item.get("sector", "Unknown")),
                correlation_group=str(item.get("correlation_group", symbol)),
                entry_price=float(item["entry_price"]) if item.get("entry_price") not in {None, ""} else None,
                opened_at=str(item.get("opened_at", "")),
                quantity=float(item["quantity"]) if item.get("quantity") not in {None, ""} else None,
            )
        )
    return positions


def _unique_symbols(symbols: list[str]) -> list[str]:
    seen: set[str] = set()
    unique: list[str] = []
    for symbol in symbols:
        normalized = symbol.strip().upper()
        if normalized and normalized not in seen:
            seen.add(normalized)
            unique.append(normalized)
    return unique


if __name__ == "__main__":
    raise SystemExit(main())
