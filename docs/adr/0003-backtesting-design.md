# ADR 0003: Rolling-origin backtesting with explicit leak guards

**Status:** accepted

## Decision
- Origins are placed so the last window ends at the last observed date:
  `cutoff_i = T - h - step * (n - 1 - i)`, step = horizon by default (non-overlapping windows).
- Every model is **refit from scratch at every origin** on `ds <= cutoff`.
- The future frame contains **only known-future covariates** (price and promo plans, calendar).
  Target, latent demand and the stockout flag are dropped before a model sees it.
- Both invariants are asserted on every fold; a test scrambles every post-cutoff target and checks the
  forecasts do not move.
- Scoring excludes stockout days (observed sales are censored there).
- Segments (smooth / intermittent / cold start) are computed from history at the origin, so the
  breakdown uses information available at decision time.
- MASE scale is computed per series from history up to the origin (seasonal-naive in-sample MAE).

## Trade-offs
- Treating promo/price plans as known is realistic for planned promotions but optimistic for
  unplanned price moves; noted in the README.
- Three origins x 28 days is a small sample; numbers are indicative, which is why the README reports
  segment counts and the CI gate uses a margin rather than an exact value.
