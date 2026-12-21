# ADR 0002: Zero-shot foundation model as a benchmark, not (yet) the served model

**Status:** accepted

## Context
Pretrained time-series foundation models (Chronos-Bolt, TimesFM, Moirai) promise good forecasts with
no training. Chronos-Bolt tiny is public on Hugging Face, ~9M parameters, and runs on CPU in seconds.

## Decision
Evaluate Chronos-Bolt **tiny, zero-shot, univariate** in the same rolling-origin backtest as every
other model, behind the same `Forecaster` port. Do not serve it by default.

## Why not serve it
- It sees no covariates. Promo, price and Diwali effects are known in advance and drive retail demand;
  a univariate model can only extrapolate history, so it misses planned spikes. In our backtest it
  clearly loses to LightGBM on promo and festival days, while being competitive on regular days.
- It adds torch (~200 MB+) to the serving image and a model download at start-up.

## Consequences
- The project shows honestly where zero-shot works (regular days, short histories, zero training
  cost) and where it does not (event-driven demand).
- Next steps that would change the decision: a covariate-aware foundation model (Chronos-2 supports
  past/future covariates and ships in the same `chronos-forecasting` package), fine-tuning on the
  catalogue, or ensembling (foundation-model baseline + LightGBM event uplift).
- CI runs the foundation model only in a separate smoke job with cached weights, never in the gate.
