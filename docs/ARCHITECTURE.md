# Architecture

Hexagonal: the core (backtesting, metrics, reconciliation, inventory simulation, serving logic)
depends only on ports in `dff/ports.py`. Adapters implement them; `dff/container.py` is the single
composition root that picks adapters from `DFF_*` settings.

```mermaid
flowchart LR
  subgraph Data
    SYN[synthetic.py<br/>store x category x SKU<br/>Diwali, promos, stockouts]
    PUB[public.py<br/>Monash Car Parts<br/>downloaded, not committed]
  end
  subgraph Ports
    F[[Forecaster]]
    A[[ArtifactStore]]
    N[[NarrativeWriter]]
  end
  subgraph Models["Model adapters"]
    SN[SeasonalNaive]
    ST[StatsModel<br/>AutoETS / AutoARIMA]
    LG[LightGBMDirect<br/>global, direct multi-horizon,<br/>quantile objectives]
    CH[ChronosBolt<br/>zero-shot, CPU]
  end
  subgraph Evaluation
    BT[backtest.py<br/>rolling origin + leak guards]
    ME[metrics.py<br/>MASE sMAPE WAPE wQL coverage]
    SEG[segments.py]
    REC[reconcile.py<br/>bottom-up, MinT-WLS]
    INV[inventory.py<br/>newsvendor cost]
    GATE{{CI gate<br/>LightGBM beats<br/>seasonal-naive}}
  end
  subgraph Serving
    API[FastAPI<br/>/forecast /forecast/narrative<br/>/actuals /monitoring/accuracy]
    CLI[dff CLI<br/>batch forecast]
    MON[ForecastMonitor<br/>WAPE + bias drift]
  end
  SYN --> BT
  PUB --> BT
  SN & ST & LG & CH -.implement.-> F
  F --> BT --> ME --> SEG
  BT --> INV
  F --> REC
  BT --> GATE
  LG -->|train| REG[(LocalArtifactStore<br/>versioned joblib + metadata)]
  REG -.implements.-> A
  A --> API
  A --> CLI
  API --> MON
  API --> N
  N -.-> TPL[TemplateNarrativeWriter]
  N -.-> CL[ClaudeNarrativeWriter<br/>claude-opus-5-5]
```

## Request path (`POST /forecast`)

```mermaid
sequenceDiagram
  participant P as Planner / system
  participant API as FastAPI
  participant S as ForecastService
  participant M as Forecaster (artifact)
  participant MON as ForecastMonitor
  P->>API: series_id, horizon, quantiles, optional promo/price plan
  API->>S: forecast()
  S->>S: history for series; future frame (price carried forward, plan overrides, calendar flags)
  S->>M: predict(history, future, quantiles)
  M-->>S: point + non-crossing quantiles
  S->>MON: log forecast (series, date, point, version)
  S-->>API: rows
  API-->>P: forecast + model version
  Note over P,MON: later: POST /actuals -> matched -> GET /monitoring/accuracy (WAPE, bias, drift)
```

## Key invariants

- **No leakage.** `fit` sees `ds <= cutoff` only; the future frame passed to `predict` contains only
  known-future columns (`price`, `promo`, `discount`, `is_holiday`, `festival_window`). Asserted on
  every fold (`_check_no_leak`) and tested by scrambling all post-cutoff targets
  (`test_forecasts_do_not_depend_on_the_future`).
- **Censored demand.** Stockout days are dropped from LightGBM labels and from scoring; the
  inventory simulation charges against latent demand (synthetic only).
- **Quantiles never cross** and are non-negative (`models/base.finalize`).
- **Every served forecast is traceable** to an immutable artifact version with training metadata.

## Modules

| path | role |
|---|---|
| `dff/data/` | panel schema, Indian retail calendar, synthetic generator, public loader |
| `dff/models/` | Forecaster adapters (lazy heavy imports; torch only for Chronos) |
| `dff/evaluation/` | backtest, metrics, segments, reconciliation, inventory, report |
| `dff/registry/` | versioned artifact store |
| `dff/monitoring/` | realised-accuracy monitor |
| `dff/llm/` | driver extraction + narrative writers |
| `dff/serving/` | FastAPI app, schemas, application service |
| `dff/pipeline.py` | workflows shared by CLI, CI gate and tests |
