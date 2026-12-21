# ADR 0001: A global LightGBM model alongside local statistical models

**Status:** accepted

## Context
Retail demand comes as thousands of short, noisy, often intermittent SKU series. Local models (ETS,
ARIMA) fit one model per series; a global model learns one function across all series.

## Decision
Ship both, and make the global LightGBM the served model:
- local AutoETS/AutoARIMA (statsforecast) as strong statistical baselines;
- a global LightGBM trained on all SKUs with scale-free inputs (`log1p` target and features), so a
  TV and a shampoo share one model.

## Consequences
- Cold-start and intermittent SKUs borrow strength from the rest of the catalogue; on our synthetic
  backtest that is where LightGBM's lead over ETS is largest (see README).
- Covariates (price, promo plan, festival calendar) enter naturally; local ETS cannot use them.
- One model to version, monitor and serve; one failure mode affects every SKU, which is why the CI
  gate and accuracy monitor exist.
- Local models remain useful for aggregates (reconciliation uses ETS base forecasts) and as sanity
  baselines. AutoARIMA was the slowest model by far on daily data.
