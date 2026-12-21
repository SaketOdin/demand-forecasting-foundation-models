# ADR 0004: Probabilistic forecasts drive inventory decisions

**Status:** accepted

## Context
Planners do not order "the forecast"; they order enough to hit a service level. A point forecast
(median or mean) systematically under-stocks whenever a stockout costs more than holding a unit.

## Decision
- Every model returns quantiles (LightGBM: one quantile objective per level; ETS/ARIMA: prediction
  intervals; seasonal-naive: empirical seasonal differences; Chronos: native quantile head).
- Quality is measured with weighted quantile loss (a discrete CRPS approximation) and interval
  coverage, not only point metrics.
- The business metric is a daily newsvendor simulation: stock the critical-ratio quantile
  `tau = p / (p + h)` (0.75 with the default 15 % stockout / 5 % holding cost rates) and charge
  holding and stockout costs against true demand.

## Consequences
- The simulation compares "order the quantile" with "order the point forecast" for each model, which
  makes the value of probabilistic output visible in money terms.
- The simulation is deliberately simple (no lead time, no carry-over, no MOQ); it ranks forecasts, it
  is not a replenishment optimiser.
- LightGBM's 80 % interval covers 78.5 % on the synthetic backtest (slightly narrow); calibration
  (conformal adjustment on backtest residuals) is the obvious next step.
