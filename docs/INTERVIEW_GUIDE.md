# Interview guide

How to walk through this project in 5, 15 or 45 minutes, and the questions it tends to draw.

## 60-second pitch
"Retail demand forecasting where I compare a zero-shot foundation model (Chronos-Bolt) with classic
baselines and a global LightGBM, under leak-free rolling-origin backtesting. I score point and
probabilistic accuracy by segment, reconcile the store/category/SKU hierarchy, and translate forecasts
into an inventory cost. LightGBM wins overall and is served through FastAPI with versioned artifacts
and realised-accuracy monitoring. The foundation model is competitive on regular days with zero
training, but loses on promo and festival days because it cannot see the promo plan."

## Walkthrough order
1. `dff/data/synthetic.py` -- what makes retail hard: promos, Diwali, stockout censoring, intermittency,
   cold start, a structural break.
2. `dff/evaluation/backtest.py` -- origins, refit per fold, the known-future frame, the leak guards and
   the scrambling test.
3. `dff/models/lgbm.py` -- direct multi-horizon with `h` as a feature, log1p + quantile equivariance,
   censored labels dropped.
4. README results -- overall, by segment, promo vs regular days, inventory cost.
5. `dff/monitoring/accuracy.py` + `dff monitor-demo` -- what happens after deployment.

## Likely questions (with short answers)

**Why is the foundation model worse than LightGBM here?** It is univariate and zero-shot: it never sees
promo, price or the festival calendar. On days without events it is close to the best model; on promo
days it does worse than AutoETS. Covariate-aware FMs (Chronos-2) or fine-tuning would be the
fair next comparison.

**Is the synthetic data rigged for LightGBM?** It contains effects LightGBM is given features for
(promos, Diwali). That mirrors real retail, where those plans are known in advance. The public Car Parts
benchmark has no covariates and is a fairer test for univariate models; the README reports it separately.

**Direct vs recursive?** Direct: no error compounding, each step uses the plan at its own date, quantiles
come straight out. Cost: more training rows (handled by sampling origins weekly).

**How do you avoid leakage?** Fit on `ds <= cutoff`; the future frame has only planned covariates; both
asserted per fold; test scrambles all future targets and checks forecasts are unchanged. Features use
prefix sums up to the origin index only.

**Why MASE and WAPE, and why weight by revenue?** MASE is scale-free and comparable across SKUs; WAPE is
what finance understands; revenue weighting makes errors on expensive fast movers count more than on
cheap slow movers. sMAPE is reported but is unstable on intermittent series.

**What does CRPS/wQL add?** It scores the whole distribution, which is what inventory decisions use. The
inventory simulation shows the money: ordering the 0.75 quantile beats ordering the point forecast.

**Stockouts?** Sales on stockout days under-state demand. They are dropped from training labels and from
scoring; the inventory simulation uses latent demand (possible only with synthetic data). In real data
you would estimate unconstrained demand or use a censored likelihood.

**Reconciliation?** Bottom-up vs MinT-WLS(structural) on ETS base forecasts; table in the README. Full
MinT-shrink needs residual covariances; not implemented.

**What would you do next?** Conformal calibration of intervals; covariate-aware foundation model;
promo-uplift model stacked on the FM; a feature store for planned promos; shared monitoring store;
champion/challenger in the registry.

## Honest limitations
- Synthetic data is simulated; numbers do not transfer to a real retailer.
- Inventory simulation has no lead time or carry-over.
- No GPU, no Docker build and no live Claude call were run locally (CI builds the image).
