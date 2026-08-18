# Stock Research Lab V2 Architecture

## Engine Layers

1. Data layer
	- Current implementation: `SyntheticDataProvider` and `YFinanceDataProvider`.
	- Future OpenBB role: richer market/fundamental/news/catalyst data.
	- Brokerage role: account state, buying power, positions, tradability, quote/order review.

2. Signal layer
	- Current implementation: deterministic quality momentum scoring.
	- Scoring weights:
		- momentum: 25%
		- catalyst: 20%
		- quality: 20%
		- technical: 15%
		- regime fit: 10%
		- risk/liquidity: 10%
	- Future Qlib role: replace or augment deterministic ranking with trained alpha models.

3. Backtest layer
	- Current implementation: simple recent return, volatility, and drawdown annotation.
	- Future vectorbt role: fast entry/exit sweeps and strategy comparison.
	- Future Qlib role: full model/backtest workflow and research tracking.

4. Allocation layer
	- Current implementation: deterministic score-bucket sizing with regime, sector, correlated exposure, cash reserve, and per-position caps.
	- PyPortfolioOpt is intentionally deferred because it is overkill for the first $200 live test.

5. Learning layer
	- Current implementation: persistent shadow learner that suggests weight changes without changing production weights.
	- Production weights are frozen until at least 50 completed trades and a human accepts the proposed change after review.
	- Future FinRL role: shadow-policy experiments and paper portfolio comparison.
	- FinRL should not drive live orders until it beats the baseline out-of-sample.

6. Execution gate
	- Current implementation: exact approval phrase required before preparing real order payloads.
	- Future automation role: generate brokerage order-review calls only after the user asks for review.
	- Real `place_equity_order`, `place_option_order`, cancel, and exercise actions remain gated.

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
- vectorbt becomes the fast backtest sweeper.
- PyPortfolioOpt becomes the production allocation optimizer.
- FinRL becomes the shadow reinforcement-learning lab.

The production automation should use the current tested engine as the safe live path, then gradually promote external-repo integrations only after each one has deterministic tests and dry-run evidence.
