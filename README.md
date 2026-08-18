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
- signal scoring ranks candidates
- backtesting checks whether the signal has recent evidence
- risk management converts candidates into bounded trade proposals
- learning updates signal weights from outcomes
- execution gates prevent accidental real-money orders

The automation should call this engine first, then write the report to a review
surface such as Notion, Linear, or a local file. Brokerage execution remains a
separate final step after exact user approval.

## Safety Model

- Long-only equities/ETFs in the current live path.
- No margin or options in the default strategy.
- Production weights are frozen; learning runs in shadow mode until enough
  completed trades are reviewed.
- Every proposed order includes a thesis, invalidation, numeric exit rules, a
  proposal hash, and an exact approval phrase.
- Generated reports and trade journals are intentionally ignored by git.

## Run Tests

```bash
python3 -m pip install -e ".[dev]"
python3 -m pytest
```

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
