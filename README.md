# demand-forecasting-foundation-models

Retail demand forecasting that puts a **zero-shot time-series foundation model (Amazon Chronos-Bolt
tiny)** next to **seasonal-naive, AutoETS, AutoARIMA and a global LightGBM**, and evaluates them the
way a planning team would: leak-free rolling-origin backtests, revenue-weighted point and
probabilistic metrics, results by demand segment and by day type, hierarchical reconciliation, and a
simulated **inventory cost**. The winning model is served with FastAPI and a batch CLI, versioned as
artifacts, and watched by a realised-accuracy monitor. An optional endpoint explains a forecast in
plain English for planners (template by default, Claude optional).

Designed and directed by Saket Gupta; code largely written with Claude (AI pair-programmer).

```mermaid
flowchart LR
  D[Synthetic retail panel<br/>or Monash Car Parts] --> B[Rolling-origin backtest<br/>refit per origin, leak guards]
  subgraph Models
    SN[seasonal-naive] & ETS[AutoETS / AutoARIMA] & LGB[LightGBM global<br/>direct multi-horizon] & FM[Chronos-Bolt<br/>zero-shot, CPU]
  end
  Models --> B
  B --> M[MASE / sMAPE / WAPE<br/>wQL ~ CRPS, coverage]
  B --> S[by segment & day type]
  B --> I[inventory cost<br/>newsvendor]
  B --> G{{CI gate:<br/>beat seasonal-naive}}
  LGB --> R[(versioned artifacts)] --> API[FastAPI /forecast<br/>/forecast/narrative] --> MON[accuracy monitor<br/>WAPE + bias drift]
  R --> CLI[batch forecast CLI]
```

## What is in the data

**Synthetic (default, seeded, fully simulated).** 3 stores x 3 categories (grocery, personal care,
electronics) x 5 SKUs = 45 daily series over two years (2024-01-01 to 2025-12-30), with trend,
weekly and yearly seasonality, Indian holidays and Holi, a ten-day **Diwali shopping ramp**
(electronics +120 %), promotions (10-35 % off, price elasticity, post-promo dip), permanent price
changes, **stockouts that censor sales**, intermittent SKUs, **cold-start** SKUs launched 100-160
days before the end, and an optional **structural break** (a store loses demand to a competitor).

**Public: Monash "Car Parts"** (Zenodo record 4656021, CC BY 4.0; 2,674 intermittent monthly series,
1998-2002). Downloaded by `dff download-public` (about 40 KB, no account) and never committed. The
backtest uses a seeded sample of 300 series with at least 10 non-zero months. It has no prices,
promotions or hierarchy, so revenue weighting becomes unit weighting there.

## Results (actual runs)

All numbers below come from runs of this repo on **Windows 11 on ARM64, CPU only, Python 3.13**
(laptop shared with other jobs, so the timing column is indicative only). Seed 7 throughout.
Chronos-Bolt is `amazon/chronos-bolt-tiny`, zero-shot. LightGBM uses 5 quantile objectives x 300 trees.
AutoARIMA is implemented and tested but left out of these runs because it was by far the slowest model
on daily data (several minutes per run on this machine).

### Synthetic dataset (simulated), seed 7, 45 SKUs, horizon 28 days, 3 rolling origins

`dff generate && dff backtest --models seasonal_naive ets lightgbm chronos_bolt --origins 3`
(origins 2025-10-07, 2025-11-04, 2025-12-02; stockout days excluded from scoring)

| model | MASE (rev-wtd) | sMAPE (rev-wtd) | WAPE (rev) | wQL (~CRPS) | 80% PI coverage | fit+predict s |
|---|---|---|---|---|---|---|
| seasonal_naive | 1.228 | 61.7% | 57.2% | 0.420 | 87.2% | 0.8 |
| AutoETS | 1.028 | 50.2% | 47.9% | 0.355 | 82.5% | 72.2 |
| **LightGBM (global, direct)** | **0.865** | **43.5%** | **40.5%** | **0.280** | 78.5% | 117.0 |
| Chronos-Bolt tiny (zero-shot) | 1.019 | 50.5% | 46.5% | 0.339 | 79.8% | 15.4 |

MASE by segment (segment decided from history at each origin; n = SKU-origin blocks):

| segment | seasonal_naive | AutoETS | LightGBM | Chronos-Bolt |
|---|---|---|---|---|
| cold start (n=13) | 1.313 | 1.227 | **0.933** | 1.100 |
| intermittent (n=21) | 0.918 | 1.051 | **0.788** | 0.793 |
| smooth (n=101) | 1.227 | 1.018 | **0.862** | 1.017 |

WAPE by day type -- **where the foundation model loses**:

| days | seasonal_naive | AutoETS | LightGBM | Chronos-Bolt |
|---|---|---|---|---|
| promo days | 60.1% | 52.7% | **41.1%** | 54.3% |
| Diwali-window days | 57.1% | 54.9% | **42.4%** | 57.4% |
| regular days | 56.8% | 44.7% | **39.6%** | 41.3% |

Chronos-Bolt is within 1.7 points of LightGBM on regular days, ties it on intermittent SKUs, and beats
AutoETS overall without any training. On promo and Diwali days it is no better than AutoETS or even
seasonal-naive, because it cannot see the promo plan or the festival calendar, and LightGBM can.

Inventory simulation (daily newsvendor, stock the 0.75 quantile = critical ratio for 15 % stockout /
5 % holding cost rates; cost charged against latent true demand, in price units, summed over the
3 x 28 days):

| model | order the 0.75 quantile | vs seasonal-naive | order the point forecast | vs seasonal-naive |
|---|---|---|---|---|
| seasonal_naive | 5,502,285 | 0.0% | 6,652,064 | +20.9% |
| AutoETS | 4,807,803 | -12.6% | 5,373,144 | -2.3% |
| **LightGBM** | **3,541,420** | **-35.6%** | 4,695,142 | -14.7% |
| Chronos-Bolt | 4,606,049 | -16.3% | 5,785,748 | +5.2% |

Ordering the quantile beats ordering the point forecast for every model: that gap is the money value
of a probabilistic forecast.

Hierarchical reconciliation (`dff reconcile`: AutoETS base forecasts at every node, 2 origins, WAPE in units):

| level | base (incoherent) | bottom-up | MinT-WLS (structural) |
|---|---|---|---|
| total | 9.5% | 10.7% | 9.6% |
| store | 14.8% | 15.5% | 14.8% |
| store x category | 21.1% | 20.7% | 20.4% |
| SKU | 40.4% | 40.4% | 40.4% |

MinT-WLS is coherent and matches or beats bottom-up at every aggregate level; at SKU level the
structural weights leave the SKU forecasts effectively unchanged here.

### Public dataset: Monash Car Parts, seed 7 (300 sampled series), horizon 6 months, 3 origins

`dff download-public && dff backtest --dataset public --models seasonal_naive ets lightgbm chronos_bolt --origins 3`

| model | MASE | sMAPE | WAPE | wQL (~CRPS) | 80% PI coverage | fit+predict s |
|---|---|---|---|---|---|---|
| seasonal_naive | 1.644 | 108.4% | 153.0% | 1.153 | 83.4% | 3.5 |
| AutoETS | 1.544 | 134.8% | 138.0% | 0.924 | 87.1% | 46.3 |
| LightGBM | **1.500** | 166.4% | **103.3%** | **0.761** | 85.4% | 55.8 |
| Chronos-Bolt tiny | 1.502 | 162.5% | 116.3% | 0.856 | 86.3% | 15.9 |

Car parts is a notoriously hard intermittent benchmark (887 of 900 blocks are intermittent): every
model has MASE above 1 and WAPE near or above 100 %. With no covariates, Chronos-Bolt essentially
ties LightGBM on MASE with zero training; LightGBM is ahead on WAPE and wQL. sMAPE is unstable on
mostly-zero series and ranks the models differently. Inventory cost (0.75 quantile policy):
LightGBM -13.9 % and Chronos-Bolt -5.2 % vs seasonal-naive, AutoETS +3.1 %.

### CI quality gate (synthetic, seed 7: 12 SKUs, 500 days, 2 origins, horizon 14)

`dff gate`: LightGBM MASE **0.590** vs seasonal-naive **1.083** (threshold: below 1.029, i.e. 5 % better) -> PASS, in seconds.

### Monitoring replay (`dff monitor-demo`, synthetic with a structural break, seed 7)

A LightGBM model is frozen 16 weeks before the end and used for weekly forecasts; store S0 loses 40 %
of demand 8 weeks before the end. Checked weekly (recent 14 days vs the first 14 days, reference WAPE
0.359): the alert fired in the weeks ending 2025-10-14 and 2025-10-21 (bias -0.22 / -0.20: the
Diwali ramp was under-forecast) and in the week ending 2025-11-18, the second week after the break
(WAPE 0.462, bias +0.232), then cleared as the lag features caught up with the new level.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
# optional foundation model (CPU wheels):
pip install torch --index-url https://download.pytorch.org/whl/cpu && pip install -e ".[fm]"

dff generate                                  # seeded synthetic panel -> .dff/data/panel.parquet
dff gate                                      # the CI quality gate (seconds)
dff backtest --models seasonal_naive ets lightgbm chronos_bolt --origins 3
dff download-public && dff backtest --dataset public --models seasonal_naive ets lightgbm chronos_bolt
dff reconcile                                 # hierarchy: base vs bottom-up vs MinT-WLS
dff train                                     # LightGBM on the full panel -> .dff/artifacts/lightgbm/v0001
dff forecast --horizon 28 --out .dff/forecasts/batch.csv   # batch forecasts for every SKU
dff narrative S0/electronics/SKU00            # plain-English drivers (template writer)
dff monitor-demo                              # accuracy monitor replayed over a structural break
dff serve                                     # http://127.0.0.1:8000/docs
```

```bash
curl -s localhost:8000/forecast -H 'content-type: application/json' -d '{
  "series_id": "S0/electronics/SKU00", "horizon": 14, "quantiles": [0.1, 0.5, 0.9],
  "plan": [{"ds": "2025-12-31", "promo": 1, "discount": 0.2}]}'
```

Endpoints: `POST /forecast`, `POST /forecast/narrative`, `POST /actuals`, `GET /monitoring/accuracy`,
`GET /series`, `GET /healthz`, `GET /readyz`, `GET /metrics` (Prometheus). Settings use the `DFF_`
prefix (`.env.example`).

## Design decisions

- **Global LightGBM, direct multi-horizon** ([ADR 0001](docs/adr/0001-global-vs-local-models.md)).
  One model across all SKUs; each row is an (origin, step) pair with the step `h` as a feature.
  Direct rather than recursive: no error compounding, every step reads the promo/price plan at its
  own date, and quantiles come straight out of quantile objectives. `log1p` target makes the model
  scale-free, and because quantiles are equivariant under monotone transforms, `expm1` maps them back
  exactly. Stockout days are removed from the labels (censored demand).
- **Zero-shot foundation model as a benchmark** ([ADR 0002](docs/adr/0002-zero-shot-foundation-model.md)).
  Chronos-Bolt tiny runs on CPU in seconds with no training, but it is univariate: no promo, price or
  festival information. It is evaluated on equal terms and not served.
- **Rolling-origin backtesting with leak guards** ([ADR 0003](docs/adr/0003-backtesting-design.md)).
  Refit per origin on `ds <= cutoff`; the future frame carries only planned covariates; asserted per
  fold and tested by scrambling all future targets.
- **Probabilistic forecasts drive inventory** ([ADR 0004](docs/adr/0004-probabilistic-forecasts-and-inventory.md)).
  Stock the critical-ratio quantile, score with weighted quantile loss and coverage, and report cost.
- **Simple reconciliation, realised-error monitoring** ([ADR 0005](docs/adr/0005-hierarchy-and-monitoring.md)).
- Hexagonal layout: ports in `dff/ports.py`, adapters in `dff/models`, `dff/registry`, `dff/llm`, one
  composition root in `dff/container.py`; pydantic-settings, structlog, Prometheus. See
  [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [docs/INTERVIEW_GUIDE.md](docs/INTERVIEW_GUIDE.md).

## Forecast narrative (optional Claude)

`POST /forecast/narrative` extracts drivers in code (change vs run-rate, promo days and estimated
uplift, Diwali/holiday days, weekly peak, planned price change, band width) and turns them into a
short note. The default writer is a deterministic template. With `DFF_LLM_PROVIDER=claude` it calls
`claude-opus-5-5` through the official `anthropic` SDK (beta Messages API with the server-side
fallback beta, adaptive thinking, explicit effort, cached system prompt, `stop_reason` checked; any
failure falls back to the template). Tests use a fake client; **no live Claude call was made** while
building this project.

## CI

`.github/workflows/ci.yml` (push and pull request): ruff, mypy, pytest; the **forecast quality gate**
(tiny fixed-seed backtest: LightGBM must beat seasonal-naive MASE by 5 %), the monitoring replay and a
generate/train/forecast smoke run; a **foundation-model smoke job** (CPU torch, Chronos-Bolt tiny on
3 series, Hugging Face cache restored with `actions/cache`); and a **Docker build** followed by an
integration test against the running container over HTTP. `.github/workflows/devcontainer.yml` builds
the dev container and runs the tests inside it.

## Run in a dev container

Needs Docker Desktop and VS Code with the **Dev Containers** extension (or the `devcontainer` CLI).
Open the repo and choose **Reopen in Container**. It uses the
`mcr.microsoft.com/devcontainers/python:1-3.12-bookworm` image, creates a virtualenv at
`/home/vscode/.venv` and installs the project with dev extras. No services are needed.

```bash
pytest -q && dff gate
dff generate && dff train && dff serve --host 0.0.0.0    # port 8000 is forwarded
```

The foundation model is optional inside the container:
`pip install torch --index-url https://download.pytorch.org/whl/cpu && pip install -e ".[fm]"`
(the CPU torch download is large and slow).

## Deploy

Multi-stage, non-root `Dockerfile` (the image trains a small seeded artifact at build time so it
starts ready), `docker-compose.yml` (API + Prometheus) and `deploy/k8s/forecast-api.yaml`
(Deployment, Service, HPA, PDB and a nightly batch-forecast CronJob).

## Honesty notes: what was and was not run

- Every number above comes from runs executed while building this repo, on the hardware stated
  (Windows on ARM64 laptop, CPU only, Python 3.13 venv). CI targets Python 3.12 on Linux; that was
  not run locally.
- The synthetic data is simulated; the latent demand used by the inventory simulation exists only
  because the data is synthetic. The inventory model is a simplified daily newsvendor.
- Promo and price plans are treated as known in advance (true for planned promotions).
- **Not run:** live Claude API calls, GPU, Docker builds (the Docker daemon was off), the GitHub
  Actions workflows and the dev container build.

## License

MIT, see [LICENSE](LICENSE).
