# Stock Research Lab V2

Auditable stock research, risk, and shadow-learning engine for a human-gated
trading workflow.

This project is research software, not financial advice. It does not place
orders by itself. The engine produces ranked candidates, bounded order
proposals, numeric exit rules, approval phrases, and idempotency metadata so a
separate execution layer can require explicit human approval before any real
trade.

The engine is intentionally split into testable layers:

- data adapters collect historical prices and account snapshots
- the opt-in discovery funnel scans a broad candidate pool for discount-plus-
  recovery setups, breakouts, relative strength, volume confirmation, and
  missed movers before the normal scorer/backtester sees a symbol
- market-session checks use `pandas-market-calendars` so runs know whether the
  as-of date is a NYSE trading session and what the last session was
- live runs require price histories to include the latest NYSE trading session,
  preventing reports from being generated on stale market data
- catalyst feeds load structured event evidence from JSON, so outside research
  collectors can plug in without changing the scoring core
- signal scoring ranks candidates
- backtesting checks whether the signal has recent evidence, with VectorBT
  strategy validation for both normal stocks and the leveraged ETF sleeve when
  installed
- risk management converts candidates into bounded trade proposals
- learning updates signal weights from outcomes
- execution gates prevent accidental real-money orders
- broker-review preflight rejects stale review snapshots, symbol mismatches, and
  excessive price drift before an order payload is prepared
- audit manifests record package versions and data ranges for reproducibility
- run fingerprints record stable config/data identities for comparing reports
  across days without relying on volatile timestamps
- report safety validation checks approval phrases, run fingerprints, proposal
  hashes, validation status, risk-gate state, and deployment totals before JSON
  output is written
- report safety validation also checks account-risk flags and position-review
  entries, so newer review sections cannot silently drift into malformed
  artifacts
- decision ledgers record immutable daily research packages with chained hashes,
  so a review or later execution step can replay-check the exact report that was
  approved
- slate-level risk summaries record deployment, concentration, cash-after-trade,
  and pairwise correlation flags
- existing-position exposure can be supplied through a positions JSON file, and
  combined existing-plus-proposed sector/group exposure is checked before review
- existing positions can also include optional cost-basis metadata, allowing the
  report to produce daily hold/trim/exit reviews with numeric stop, profit,
  time, technical, and regime triggers
- deterministic stress tests estimate market shock, volatility shock, and
  leveraged gap-down losses across the combined existing-position plus proposed
  slate stress base before review
- final risk gate blocks executable proposals when hard risk flags are present
- failed strategy validation blocks executable proposals before final review
- strategy sweeps compare nearby leveraged ETF hold/exit variants without
  changing live production rules
- leveraged ETF sweeps use scikit-learn `TimeSeriesSplit`-style chronological
  out-of-sample folds with an embargo gap, then penalize variants that only
  work in one lucky interval
- QuantStats analytics add Sharpe, Sortino, Calmar, VaR, CVaR, volatility, and
  drawdown diagnostics to VectorBT validation results
- optional trade journals summarize closed outcomes for learning review
- account-level kill switches evaluate the trade journal before final review and
  hard-block new proposals after defined loss/drawdown breaches

The automation should call this engine first, then write the report to a review
surface such as Notion, Linear, or a local file. Brokerage execution remains a
separate final step after exact user approval.

## Safety Model

- Long-only equities/ETFs in the current live path.
- No margin or options in the default strategy.
- Production weights are frozen; learning runs in shadow mode until enough
  completed trades are reviewed.
- A supplied trade journal can pause new proposals when the experiment hits
  three consecutive losses, a realized drawdown above 2% of account value, or a
  same-day realized loss above 0.8% of account value.
- Every proposed order includes a thesis, invalidation, numeric exit rules, a
  proposal hash, and an exact approval phrase.
- Every report includes run, config, and data fingerprints so a review note,
  journal entry, or later execution check can refer to the exact research run.
- Optional decision-ledger entries add a stable decision hash and chained record
  hash; if the report is edited after review, replay verification fails.
- When proposals exist, the approval phrase includes the run fingerprint, so
  stale approval text from a different run is rejected by execution preflight.
- Invalid internal report states fail before the automation writes the output
  file, which keeps corrupted reports out of review surfaces.
- Live data freshness is enforced before scoring, so stale price histories fail
  before candidates or proposals are generated.
- Stock candidates with failed VectorBT validation are excluded from executable
  proposals; watch candidates remain visible for human review.
- Real order preparation can attach a broker review snapshot; if supplied, it
  must be fresh and within the configured price-drift tolerance.
- Production brokerage execution should instantiate `ExecutionGate` with
  `require_broker_review=True`, which rejects any real-order preparation that
  does not include a fresh broker review snapshot.
- Production brokerage execution should also instantiate `ExecutionGate` with
  `require_decision_record=True`, which rejects any real-order preparation that
  has not been matched to a replay-verified decision-ledger record.
- If the final risk gate blocks a slate, the report preserves the risk evidence
  but returns `No orders proposed` for execution.
- Stress loss flags use the combined stress base when positions are supplied, so
  a small new order can still be blocked if current holdings make the whole
  account shock loss too large.
- Orders that would stack into already crowded existing sector or correlation
  group exposure are hard-blocked before execution review.
- Generated reports and trade journals are intentionally ignored by git.

## Run Tests

```bash
python3 -m pip install --upgrade pip
python3 -m pip install -e ".[dev,live]"
python3 -m pytest
```

The tested stack pins `vectorbt==0.28.2`, `PyPortfolioOpt==1.5.5`, and
`pandas-market-calendars>=4,<5`, with `quantstats>=0.0.62,<0.1`,
`scikit-learn>=1.3,<2`, and `numpy>=1.23.5,<1.24`, so the VectorBT/Numba
backtester, QuantStats analytics layer, scikit-learn time-series splitter,
PyPortfolioOpt HRP allocator, and NYSE calendar work in the same Python 3.9
environment.

## Dry Run

```bash
./run_stock_lab.sh --synthetic --output outputs/latest_run.json
```

The runner sets `PYTHONPATH=src` so the package works before installation.

For direct invocation:

```bash
PYTHONPATH=src python3 -m stock_lab.cli --synthetic --output outputs/latest_run.json
```

## Live Data

Install the optional live dependency to pull market history through yfinance:

```bash
python3 -m pip install -e ".[live]"
PYTHONPATH=src python3 -m stock_lab.cli --live --symbols MSFT,ANET,SPY
```

To test the optional PyPortfolioOpt hierarchical risk parity allocator:

```bash
PYTHONPATH=src python3 -m stock_lab.cli --live --symbols MSFT,ANET,SPY --allocation-model hrp
```

To attach a closed-trade journal to the daily report:

```bash
PYTHONPATH=src python3 -m stock_lab.cli --live --trade-journal outputs/trade_journal.json
```

The journal is not passive. It feeds the account-risk guard: if recent realized
outcomes breach the kill-switch policy, the report preserves the pre-gate risk
evidence but returns `No orders proposed`.

To attach current holdings from a broker/account snapshot:

```bash
PYTHONPATH=src python3 -m stock_lab.cli \
  --live \
  --positions-file outputs/current_positions.json \
  --output outputs/latest_run.json
```

The positions file is a JSON list with `symbol`, `market_value`, `sector`, and
`correlation_group`. It can also include `entry_price`, `opened_at`, and
`quantity`. The engine reports existing and combined exposure, hard-blocks new
proposals that push a touched sector above 40% of account value or a touched
correlation group above 50%, and adds a daily position review for each supplied
holding.

Position reviews are advisory until explicitly routed through the normal
approval/execution gate. The report can say `HOLD`, `TRIM`, `EXIT`, or `REVIEW`,
but no sell/trim order is placed automatically.

To write an immutable decision record for replay review:

```bash
PYTHONPATH=src python3 -m stock_lab.cli \
  --live \
  --decision-ledger outputs/decision_ledger.json \
  --output outputs/latest_run.json
```

The decision ledger stores the run/config/data fingerprints, proposal hashes,
approval phrase, decision hash, and chained record hash. Recording the same
decision twice is idempotent; recording a different decision under the same run
fingerprint is rejected.

Before any later broker-review or execution step, replay-check the saved report:

```bash
PYTHONPATH=src python3 -m stock_lab.cli \
  --decision-ledger outputs/decision_ledger.json \
  --verify-report outputs/latest_run.json
```

This verifies the ledger chain, recomputes proposal hashes from the saved JSON,
and confirms the saved report still matches the recorded decision hash.

The intended live execution sequence is:

1. Generate the research report.
2. Record the report in the decision ledger.
3. Replay-verify the saved report JSON against the ledger.
4. Fetch a fresh broker/quote review.
5. Require the exact user approval phrase from the verified report.
6. Prepare the order payload through `ExecutionGate(require_decision_record=True, require_broker_review=True)`.
7. Record the prepared logical order in the execution ledger before any retry.

To attach structured catalyst/event evidence:

```bash
PYTHONPATH=src python3 -m stock_lab.cli \
  --live \
  --catalyst-feed outputs/catalysts_today.json \
  --output outputs/latest_run.json
```

The catalyst feed is a JSON list. Each record should include a `symbol` plus
structured fields such as `event_type`, `earnings_surprise`,
`guidance_revision`, `analyst_revision_30d`, `major_product_event`,
`sector_strength`, `catalyst_age_days`, `source_confidence`, `source_title`,
and `source_url`. Bad categorical values and string booleans are rejected so
external collectors cannot silently poison a run.

## Discovery Funnel

Discovery is opt-in. It does not place orders and it does not replace the
normal stock scorer, backtester, allocation, or final risk gate. It creates a
separate discovery report, then passes the shortlist into the same audited
research run:

```bash
PYTHONPATH=src python3 -m stock_lab.cli \
  --live \
  --discover \
  --discovery-symbols NVDA,MSFT,AAPL,BE,PLTR,CRWD,DDOG,IONQ,RKLB \
  --previous-universe MSFT,ANET,SPY \
  --positions-file outputs/current_positions.json \
  --output outputs/discovery_run.json
```

The funnel requires recovery and confirmation for a discount candidate, scores
breakouts separately, retains supplied holdings for review, and audits large
5-day/10-day movers absent from the prior universe. `--discovery-symbols` is
the source universe. The built-in seed list is useful for a first pass, but it
is not a complete exchange-wide scanner; a production full-market scan needs a
complete symbol-universe provider plus earnings/news/fundamental feeds.

To scan the current US exchange-listed equity universe, excluding ETFs, funds,
warrants, units, notes, preferreds, and test issues, run:

```bash
PYTHONPATH=src python3 -m stock_lab.cli \
  --live \
  --full-market \
  --account-value 1000 \
  --buying-power 1000 \
  --cash 1000 \
  --first-week-budget 200 \
  --universe-output outputs/us_equity_universe.json \
  --output outputs/full_market_run.json
```

The command downloads Nasdaq Trader's Nasdaq-listed and other-listed symbol
directories, writes the exact universe snapshot, batches historical downloads,
records data-provider failures, runs every usable symbol through discovery and
the normal scoring/backtest/risk pipeline, and keeps execution human-gated.
`--max-discovered-symbols` limits ordinary discovery runs but does not truncate
`--full-market`; full-market mode sends every symbol that passes data-quality
filters into the downstream engine.

## Leveraged ETF Tactical Sleeve

The leveraged mode is a separate experimental sleeve for short-term, high-risk
ETF ideas such as TQQQ, SOXL, UPRO, SPXL, FNGU, LABU, and UDOW. It is not a
buy-and-hold portfolio engine.

It adds stricter gates:

- blocks new long leveraged ETF entries in weak or risk-off regimes by default
- rejects falling-knife setups even when the ETF is deeply discounted
- looks for discount plus recovery confirmation
- proposes only tiny starter sizes
- uses numeric exits: hard stop, take-profit trim, time stop, and regime exit
- reviews supplied open leveraged ETF positions daily and flags exits in weak or
  risk-off regimes
- annotates candidates with a VectorBT walk-forward check based only on
  prior-day signals, including return, drawdown, win rate, profit factor, and
  trade count
- blocks order proposals when backtest validation fails explicit edge,
  drawdown, and evidence gates
- reports worst-case deterministic stress loss for the proposed slate
- surfaces walk-forward stability, including positive-window ratio and worst
  validation-window return
- runs a compact parameter sweep across nearby hold-period variants so review
  can see whether the current settings are robust or fragile
- each swept variant includes out-of-sample fold evidence: positive fold ratio,
  worst unseen fold return, and a robustness score used in ranking

Example:

```bash
PYTHONPATH=src python3 -m stock_lab.cli \
  --leveraged \
  --live \
  --account-value 1000.98 \
  --buying-power 844 \
  --cash 844 \
  --first-week-budget 150 \
  --output outputs/latest_leveraged.json
```

Event weeks can be marked explicitly without bypassing the regime gate:

```bash
PYTHONPATH=src python3 -m stock_lab.cli --leveraged --live --event-symbols TQQQ,SOXL
```

For richer leveraged ETF event evidence, prefer the structured feed:

```bash
PYTHONPATH=src python3 -m stock_lab.cli \
  --leveraged \
  --live \
  --catalyst-feed outputs/leveraged_catalysts_today.json \
  --output outputs/latest_leveraged.json
```
