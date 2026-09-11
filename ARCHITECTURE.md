# Stock Research Lab V2 Architecture

## Engine Layers

1. Data layer
	- Current implementation: `SyntheticDataProvider` and `YFinanceDataProvider`.
	- Price history validation rejects missing values, duplicate timestamps, unsorted dates, non-positive prices, and stale data when a staleness bound is supplied.
	- Existing holdings can be supplied via a positions JSON file containing symbol, market value, sector, and correlation group.
	- Position metadata can optionally include entry price, open date, and quantity for exit/trim monitoring.
	- Market-session context uses `pandas-market-calendars` for NYSE trading-session and last-session checks, with a conservative business-day fallback only if the package is unavailable.
	- Live CLI runs set `require_fresh_data=true`, forcing every price history to include the latest NYSE trading session before scoring begins.
	- Structured catalyst feeds load externally collected event evidence from JSON, validate categorical fields, and keep the highest-scoring event per symbol.
	- Future OpenBB/news/filings role: richer market/fundamental/news/catalyst collection that writes into the same structured feed contract.
	- Brokerage role: account state, buying power, positions, tradability, quote/order review.

2. Discovery layer
	- `MarketDiscoveryFunnel` is an opt-in broad scan that runs before signal scoring.
	- It scores drawdown/discount, recovery, relative strength versus QQQ when available,
	  volume confirmation, breakout status, and realized-volatility risk.
	- A discount candidate is categorized as `discount_recovery` only when it has both
	  a meaningful drawdown and a positive recovery above its short moving average.
	- `audit_missed_moves` records large 5-day/10-day movers absent from the previous
	  universe so the candidate source can be improved over time.
	- The shortlist is evidence for the existing engine, not an executable signal:
	  every symbol still passes normal scoring, validation, backtesting, allocation,
	  portfolio risk, and human approval gates.
	- The source universe is explicit and auditable. Built-in symbols are only a
	  liquid/thematic seed list; a complete market scan requires a full universe provider.

3. Signal layer
	- Current implementation: deterministic quality momentum scoring.
	- Catalyst scoring uses structured event records when supplied, otherwise falls back to price-derived default catalyst estimates.
	- Scoring weights:
		- momentum: 25%
		- catalyst: 20%
		- quality: 20%
		- technical: 15%
		- regime fit: 10%
		- risk/liquidity: 10%
	- Future Qlib role: replace or augment deterministic ranking with trained alpha models.

4. Backtest layer
	- Stock implementation: VectorBT signal validation for trend-following stock entries, technical exits, time exits, hard stops, take-profit stops, fees, and slippage, with simple recent-return fallback when VectorBT is unavailable.
	- Leveraged ETF implementation: VectorBT signal backtests for entries, exits, hard stops, take-profit trims, fees, and slippage.
	- Leveraged ETF sweep: compact parameter sweeps compare nearby max-hold, stop, and take-profit variants using the same VectorBT adapter.
	- Future Qlib role: full model/backtest workflow and research tracking.

5. Allocation layer
	- Current implementation: deterministic score-bucket sizing with regime, sector, correlated exposure, cash reserve, and per-position caps.
	- Optional implementation: PyPortfolioOpt hierarchical risk parity (`allocation_model="hrp"`) for correlation-aware sizing, with automatic fallback to score buckets.
	- Candidate validation gate: failed stock or leveraged ETF validation removes the candidate from executable proposals while keeping it visible in the research report.
	- Combined exposure gate: proposed orders are checked against existing holdings for touched sectors and correlation groups.
	- Position monitor: existing holdings are reviewed with explicit hold/trim/exit/review actions before final human review. Missing cost basis produces `REVIEW`, not an executable exit.
	- Final risk gate: hard deployment, stress, and combined-exposure flags remove executable proposals while preserving the pre-gate risk summary for review.
	- Account kill-switch flags from the trade journal are merged into the same final risk gate, so repeated losses or realized drawdown pauses new proposals.

6. Learning layer
	- Current implementation: persistent shadow learner that suggests weight changes without changing production weights.
	- Trade journal analyzer converts closed trades into net-of-fee realized PnL, win rate, expectancy, drawdown, and grouped strategy/validation summaries.
	- Account risk guard reads the same trade journal and emits hard-block flags for three consecutive losses, realized drawdown greater than 2% of account value, or same-day realized loss greater than 0.8% of account value.
	- Production weights are frozen until at least 50 completed trades, human acceptance, offline backtest review, and walk-forward review all pass.
	- Future FinRL role: shadow-policy experiments and paper portfolio comparison.
	- FinRL should not drive live orders until it beats the baseline out-of-sample.

7. Execution gate
	- Current implementation: exact approval phrase required before preparing real order payloads.
	- Report-generated approval phrases bind exact orders to the audit `run_fingerprint`, so stale approvals from another research run do not pass preflight.
	- Execution should verify the reviewed report against the decision ledger before preparing a broker payload, so edited or regenerated reports cannot inherit old approval context.
	- Broker review preflight can bind a fresh quote/review snapshot to the order payload and rejects stale reviews, symbol mismatches, and excessive price drift.
	- Production brokerage execution should use strict broker-review mode, which rejects real-order preparation unless a fresh broker review snapshot is supplied.
	- Production brokerage execution should use strict decision-record mode, which rejects real-order preparation unless the order slate, run fingerprint, proposal hashes, approval phrase, stable decision hash, and risk-gate status match a replay-verified decision-ledger entry.
	- Persistent execution ledger records prepared logical orders, run fingerprints, and broker-review metadata, and blocks duplicate proposal hashes across retries.
	- Future automation role: generate brokerage order-review calls only after the user asks for review.
	- Real `place_equity_order`, `place_option_order`, cancel, and exercise actions remain gated.

8. Reporting and audit layer
	- Current implementation: markdown and JSON reports include market regime, candidate ranking, proposal slate, approval gate, package/data audit metadata, and portfolio risk summary.
	- Audit manifests record market-calendar source, run date, whether that date is a trading session, and the last valid session.
	- Audit manifests include stable run, config, and data fingerprints. These intentionally exclude volatile generation timestamps and `RunConfig.created_at`, while still changing when strategy settings or input price snapshots change.
	- Report safety validation runs before output files are written. It verifies fingerprint presence, run-bound approval phrases, unique proposal hashes, proposal/candidate consistency, failed-validation exclusion, risk-gate consistency, and deployment totals.
	- Report safety validation also verifies strategy-sweep shape, account-risk flag propagation, account kill-switch/risk-gate consistency, and position-review action/triggers/position matching.
	- Decision ledger entries can be written after a valid report is generated. They store the run/config/data fingerprints, proposal hashes, approval phrase, stable decision hash, previous record hash, and current record hash.
	- Decision hashes intentionally ignore volatile generation timestamps while changing when proposals, risk state, candidate evidence, or approval text changes.
	- Decision-ledger replay verification detects missing entries, edited reports, changed proposal hashes, invalid approval phrases, and broken ledger chains.
	- Reports include catalyst evidence and audit metadata records catalyst-feed path and symbols when supplied.
	- Portfolio risk summary tracks proposed deployment, existing position value, deployment/account, cash after deployment, proposed sector/group exposure, existing sector/group exposure, combined sector/group exposure, max pairwise correlation, and risk flags.
	- Stress tests use proposed deployment plus existing position value as the stress base when holdings are supplied, so account shock loss is not understated.
	- Position review summary lists current price, unrealized return, action, triggers, and exact exit-rule rationale for every supplied holding.
	- Account risk summary reports trading-allowed status, consecutive losses, realized drawdown, same-day realized PnL, and account kill-switch flags.
	- Stress summary estimates market shock, volatility shock, and leveraged gap-down PnL before any approval phrase can be used.
	- Final risk gate status is reported separately from raw risk flags so reviewers can distinguish warnings from hard blockers.
	- Optional trade journal summaries are included when a journal path is supplied.

## Leveraged ETF Tactical Sleeve

The leveraged ETF path is intentionally separate from the normal equity engine.
It is for short-term, high-risk experiments in daily-reset products, not
long-term portfolio construction.

- Universe: TQQQ, QLD, UPRO, SPXL, SOXL, USD, TECL, FNGU, BULZ, WEBL, LABU,
  UDOW, TNA, and URTY by default.
- Regime gate: QQQ primary and SPY secondary. New long leveraged entries are
  blocked in weak or risk-off regimes unless explicitly run with
  `--allow-weak-leverage`.
- Setup gate: prefers discount plus recovery. A deep drawdown alone is not a
  signal; falling-knife setups are rejected.
- Sizing: two positions max by default, $25-$75 per position, max total
  deployment controlled by `--first-week-budget`.
- Events: `--event-symbols` can boost catalyst scores for explicit event
  contexts such as major semiconductor earnings, CPI/FOMC, or big-tech
  reporting weeks, but event boosts do not bypass the regime gate.
- Structured events: `--catalyst-feed` is preferred for production because it
  preserves source title, URL, confidence, age, and event type in the JSON and
  markdown reports.
- Exits: hard stop, take-profit trim, time stop, technical failure, and regime
  failure are encoded numerically in every proposal.
- Backtest: candidates receive a VectorBT walk-forward annotation using only
  prior-day signal data. The run models entries, time exits, hard stops,
  take-profit trims, fees, and slippage, then surfaces total return, max
  drawdown, win rate, profit factor, and trade count. If VectorBT is unavailable,
  the engine falls back to the simpler prior-day walk-forward check.
- Validation: failed VectorBT evidence gates are hard blockers for leveraged
  ETF order proposals even when raw setup score is high.
- Stability: VectorBT results surface positive-window ratio, average validation
  window return, and worst validation window return so review can detect brittle
  performance.
- Parameter sweep: reports compare a compact set of nearby hold/exit variants
  for the top leveraged ETF candidates, but sweep results do not automatically
  change live production rules.

The live automation should run the normal equity engine and the leveraged
tactical sleeve as separate reports. Leveraged proposals should require fresh
broker review and exact user confirmation even when the account is explicitly
experimental.

## First-Week Live Rules

- Account: use a small dedicated experimental account, never a primary savings account.
- Max live deployment: $200.
- Target positions: 2-4.
- Max per ticker: $75.
- Long-only equities/ETFs.
- No margin.
- No options until the account supports options and a specific order is approved.
- Every proposed order must include thesis, invalidation, and exit plan.
- Exit plans must use numeric rules: hard stop, trim threshold, catalyst threshold, time stop, technical exit, and regime exit.
- Every real-order payload must include a stable proposal hash and idempotency key.

## How The Open-Source Stack Meshes

- OpenBB becomes the broad research/catalyst data interface.
- yfinance remains the free fallback for OHLCV history.
- Qlib becomes the serious ML feature/ranking workflow.
- vectorbt powers the current leveraged ETF backtest layer and remains the fast
  stock/leveraged signal validation engine plus fast sweep engine for strategy
  comparison.
- pandas-market-calendars supplies exchange-session awareness so automations can
  distinguish live trading days from weekends and holidays.
- PyPortfolioOpt powers the optional HRP allocation path and remains the
  candidate for more advanced portfolio construction.
- FinRL becomes the shadow reinforcement-learning lab.

The production automation should use the current tested engine as the safe live path, then gradually promote external-repo integrations only after each one has deterministic tests and dry-run evidence.
