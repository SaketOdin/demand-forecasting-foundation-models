# demand-forecasting-foundation-models

Retail demand forecasting that puts a **zero-shot time-series foundation model (Amazon Chronos-Bolt
tiny)** next to **seasonal-naive, AutoETS, AutoARIMA and a global LightGBM**, and evaluates them the
way a planning team would: leak-free rolling-origin backtests, revenue-weighted point and
probabilistic metrics, results by demand segment and by day type, hierarchical reconciliation, and a
simulated **inventory cost**. The winning model is served with FastAPI and a batch CLI, versioned as
artifacts, and watched by a realised-accuracy monitor. An optional endpoint explains a forecast in
plain English for planners (template by default, Claude optional).

## Contents

- [The problem](#the-problem)
- [The solution](#the-solution)
- [What is in the data](#what-is-in-the-data)
- [Architecture](#architecture)
- [High-level design](#high-level-design)
- [Low-level design](#low-level-design)
- [Design decisions](#design-decisions)
- [Quickstart](#quickstart)
- [Configuration](#configuration)
- [Results (actual runs)](#results-actual-runs)
- [Forecast narrative (optional Claude)](#forecast-narrative-optional-claude)
- [CI](#ci)
- [Run in a dev container](#run-in-a-dev-container)
- [Deploy](#deploy)
- [Honesty notes: what was and was not run](#honesty-notes-what-was-and-was-not-run)
- [Glossary](#glossary)
- [License](#license)

## The problem

A shop has to decide how much to order before it knows what will sell. Too much ties up money and is thrown away; too little loses sales.

New "foundation models" for time series promise good forecasts with no training. Are they better than classic methods, or than a very simple rule? Comparisons are often unfair:

- Future information leaks into the test.
- One lucky period decides the winner.
- Only an error percentage is reported, although the shop pays in money.

## The solution

Test five methods the way a planning team would:

| Method | Idea |
|---|---|
| Seasonal naive | Same as last week. The bar every other method must beat |
| AutoETS, AutoARIMA | Classic statistics, one model per product |
| LightGBM | One machine-learning model for all products, with prices, promotions and holidays |
| Chronos-Bolt | A ready-made foundation model, used without training |

Forecast from several past dates using only what was known then, measure error **and** the cost of stock, and serve the trained model with accuracy monitoring. The outcome is in [Results](#results-actual-runs).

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

## Architecture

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

## High-level design

### Main parts

| Part | What it is responsible for | Code |
|---|---|---|
| **Sales data** | Daily sales, prices and promotions. |  |
| **Data table** | One row per product per day, with checks. | [`future_frame`](dff/data/schema.py) |
| **Backtest** | Hides the future, forecasts it, then compares. | [`run_backtest`](dff/evaluation/backtest.py) |
| **Models** | All models offer the same fit and predict. | [`make_model`](dff/models/__init__.py) |
| **Scores** | Turns results into tables. | [`build_report`](dff/evaluation/report.py) |
| **Stock cost** | Works out what the forecasts would cost a shop. | [`simulate`](dff/evaluation/inventory.py) |
| **Model store** | Keeps each trained model as a version. | [`LocalArtifactStore`](dff/registry/artifacts.py) |
| **Forecast service** | Loads the latest model and answers requests. | [`ForecastService`](dff/serving/service.py) |
| **Monitor** | Compares old forecasts with real sales. | [`ForecastMonitor`](dff/monitoring/accuracy.py) |

### Layers

| Layer | Purpose | Where |
|---|---|---|
| Command line and workflows | Every job you can start | [`dff/cli.py`](dff/cli.py), [`dff/pipeline.py`](dff/pipeline.py) |
| Data | Made-up data, public data and the calendar | [`dff/data`](dff/data) |
| Models | Five ways to forecast, all used the same way | [`dff/models`](dff/models) |
| Evaluation | Fair tests, scores and stock cost | [`dff/evaluation`](dff/evaluation) |
| Serving | Web service and saved models | [`dff/serving`](dff/serving), [`dff/registry`](dff/registry) |
| After release | Accuracy checks and plain explanations | [`dff/monitoring`](dff/monitoring), [`dff/llm`](dff/llm) |
| Shared basics | Settings, interfaces and logs | [`config.py`](dff/config.py) [`container.py`](dff/container.py) [`ports.py`](dff/ports.py) [`observability.py`](dff/observability.py) |

### Tech stack

| Technology | Used for |
|---|---|
| Python + pandas | Handles the sales tables |
| LightGBM | One trained model for all products |
| Chronos-Bolt | Amazon's ready-made forecasting model |
| statsforecast | Classic statistical models |
| FastAPI | Serves forecasts over the web |
| Claude (optional) | Explains a forecast in plain English |

## Low-level design

### Step by step: comparing the models

1. The command loads or makes the sales table. [`cmd_backtest`](dff/cli.py)
2. generate() makes two years of realistic sales with holidays and promotions. [`generate`](dff/data/synthetic.py)
3. cutoffs() picks several past dates to forecast from. [`cutoffs`](dff/evaluation/backtest.py)
4. For each date, only earlier rows are given to the model, and this is checked. [`_check_no_leak`](dff/evaluation/backtest.py)
5. Each model learns and predicts, including a low and a high estimate. [`run_backtest`](dff/evaluation/backtest.py)
6. Forecasts are compared with what really happened. [`block_metrics`](dff/evaluation/metrics.py)
7. The stock cost of each model is worked out. [`simulate`](dff/evaluation/inventory.py)
8. A gate fails the build if the model does not beat the simple rule. [`quality_gate`](dff/pipeline.py)

### Step by step: asking for a forecast

1. The trained model is saved as a new version. [`train_and_register`](dff/pipeline.py)
2. At start-up the newest version is loaded. [`load_model`](dff/container.py)
3. A request arrives with product, days and planned promotions. [`create_app.forecast`](dff/serving/api.py)
4. The service builds the future rows and predicts. [`ForecastService.forecast`](dff/serving/service.py)
5. The forecast is logged, so it can be checked later. [`ForecastMonitor.log_forecasts`](dff/monitoring/accuracy.py)
6. When real sales arrive, the error is measured. [`ForecastMonitor.report`](dff/monitoring/accuracy.py)

### One table for all data

Every source becomes the same panel: one row per product and day (or month) with sales, price, promotion and calendar columns. Models see only this shape, and all have the same `fit` and `predict`.

### Backtest without looking ahead

```mermaid
flowchart LR
    subgraph Origin 1
      A1[Known history] --> B1[Forecast 28 days]
    end
    subgraph Origin 2
      A2[Longer history] --> B2[Forecast 28 days]
    end
    subgraph Origin 3
      A3[Longest history] --> B3[Forecast 28 days]
    end
    B1 --> S[Compare with real sales]
    B2 --> S
    B3 --> S
```

`cutoffs()` steps back from the last date, and `_check_no_leak()` stops the run if a row after the cut-off reaches a model.

### Forecasts are ranges

Each model gives a low, middle and high value (quantiles 0.1, 0.5 and 0.9), because ordering for an average day leaves a shop empty on a busy one.

### From forecast to money

For each day: `holding cost = 0.05 x price x units left over` and `stock-out cost = 0.15 x price x units short`. The best stock level is the quantile `0.15 / (0.15 + 0.05) = 0.75`, so the simulation orders the 75th percentile, and also tries ordering the plain forecast.

### Gate and monitoring

- **Build gate:** LightGBM must beat seasonal naive by at least 5% on MASE, on a small fixed data set.
- **In use:** each forecast is stored. When real sales arrive, the last 14 days are compared with the first 14. An alarm is raised if the error grew by more than 25%, or if the forecast is constantly too high or too low.

### HTTP API

`POST /forecast` · `POST /forecast/narrative` (plain-English explanation) · `POST /actuals` · `GET /monitoring/accuracy` · `GET /series` · `/healthz` `/readyz` `/metrics`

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

## Configuration

Settings are read from environment variables or a `.env` file (start from [`.env.example`](.env.example)).

<details>
<summary>All 18 settings with their defaults</summary>

From [`dff/config.py`](dff/config.py):

| Environment variable | Default |
|---|---|
| `DFF_ENV` | `dev` |
| `DFF_SERVICE_NAME` | `demand-forecasting-foundation-models` |
| `DFF_WORK_DIR` | `.dff` |
| `DFF_SEED` | `7` |
| `DFF_SERVE_MODEL` | `lightgbm` |
| `DFF_SERVE_VERSION` | `latest` |
| `DFF_DEFAULT_QUANTILES` | `(0.1, 0.5, 0.9)` |
| `DFF_MAX_HORIZON` | `56` |
| `DFF_CHRONOS_MODEL_ID` | `amazon/chronos-bolt-tiny` |
| `DFF_CHRONOS_DEVICE` | `cpu` |
| `DFF_HOLDING_COST_RATE` | `0.05` |
| `DFF_STOCKOUT_COST_RATE` | `0.15` |
| `DFF_MONITOR_WINDOW_DAYS` | `14` |
| `DFF_MONITOR_TOLERANCE` | `0.25` |
| `DFF_LLM_PROVIDER` | `fake` |
| `DFF_LLM_MODEL` | `claude-opus-5-5` |
| `DFF_LLM_EFFORT` | `low` |
| `DFF_LLM_MAX_TOKENS` | `2000` |

</details>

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

## Glossary

| Word | Meaning |
|---|---|
| **Horizon** | How many days ahead you forecast |
| **Backtest** | Testing a forecast on past data |
| **Leakage** | When a test accidentally shows the model the future |
| **Zero-shot** | Using a ready-made model without training it on your data |
| **Quantile** | A value that sales stay under a given share of the time |
| **WAPE** | Total error as a share of total sales |
| **Seasonal-naive** | Predicting the same as one season ago |

## License

MIT, see [LICENSE](LICENSE).
