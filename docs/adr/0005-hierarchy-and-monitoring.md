# ADR 0005: Simple hierarchical reconciliation and realised-error monitoring

**Status:** accepted

## Reconciliation
Store, category and SKU forecasts must add up for planners to trust them. We reconcile point forecasts
with **bottom-up** and **MinT with structural WLS weights** (diagonal `W` proportional to the number of
SKUs under each node). Full MinT with a shrunk residual covariance needs in-sample residuals at every
node and is left as future work. Quantiles are not reconciled (they do not add linearly).

## Monitoring
Input-drift metrics (PSI on features) say little about a forecaster. We monitor **realised accuracy**:
log every served forecast, match actuals when they arrive, compare recent-window WAPE with a reference
window and watch bias. The monitor is replayed over a synthetic structural break in CI: it fires on the
Diwali under-forecast and in the second week after the break, then clears as the lag features adapt.

## Consequences
- The monitor stores JSONL per replica; production needs a shared table (noted in the k8s manifest).
- Thresholds (25 % WAPE increase, 20 % bias) are conventions to tune per catalogue.
