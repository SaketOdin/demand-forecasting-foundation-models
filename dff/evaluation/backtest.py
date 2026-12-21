"""Rolling-origin backtesting with no leakage.

Origins (cutoffs) are placed so the last window ends at the last date in the panel:
``cutoff_i = T - horizon - step * (n_origins - 1 - i)``. For every cutoff and every model:

1. ``history = panel[ds <= cutoff]`` -- the only data ``fit`` and the feature code ever see;
2. ``future = future_frame(...)`` -- dates after the cutoff with *known-future* covariates
   (price/promo plan, calendar); target, latent demand and stockout flags are dropped;
3. the model is refit from scratch (``fit``) and asked to ``predict``;
4. predictions are joined back to actuals for scoring.

Guards in :func:`_check_no_leak` assert both invariants on every fold. Censored (stockout) days
are kept in the forecast output but excluded from scoring, because observed sales on those days
are not demand.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import pandas as pd
import structlog

from dff.data.schema import DS, ID, TARGET_ONLY, FreqSpec, Y, future_frame, qcol
from dff.evaluation.metrics import mase_scale
from dff.evaluation.segments import classify
from dff.ports import Forecaster

log = structlog.get_logger()

ModelFactory = Callable[[], Forecaster]


@dataclass(frozen=True)
class BacktestConfig:
    horizon: int
    n_origins: int = 3
    step: int | None = None  # defaults to the horizon (non-overlapping windows)
    quantiles: tuple[float, ...] = (0.1, 0.25, 0.5, 0.75, 0.9)


@dataclass
class BacktestResult:
    forecasts: pd.DataFrame  # model, unique_id, cutoff, ds, y, demand, price, promo, ..., point, q*
    meta: pd.DataFrame  # unique_id, cutoff, scale, segment, n_obs
    timings: dict[str, float] = field(default_factory=dict)
    cutoffs: list[pd.Timestamp] = field(default_factory=list)


def cutoffs(panel: pd.DataFrame, cfg: BacktestConfig, spec: FreqSpec) -> list[pd.Timestamp]:
    last = pd.Timestamp(panel[DS].max())
    step = cfg.step or cfg.horizon
    return [last - (cfg.horizon + step * (cfg.n_origins - 1 - i)) * spec.offset for i in range(cfg.n_origins)]


def _check_no_leak(history: pd.DataFrame, future: pd.DataFrame, cutoff: pd.Timestamp) -> None:
    if len(history) and history[DS].max() > cutoff:
        raise AssertionError(f"history extends past cutoff {cutoff}")
    if len(future) and future[DS].min() <= cutoff:
        raise AssertionError("future frame starts at or before the cutoff")
    leaked = [c for c in TARGET_ONLY if c in future.columns]
    if leaked:
        raise AssertionError(f"target columns visible in the future frame: {leaked}")


def run_backtest(panel: pd.DataFrame, factories: dict[str, ModelFactory], cfg: BacktestConfig,
                 spec: FreqSpec) -> BacktestResult:
    fc_frames, meta_rows = [], []
    timings: dict[str, float] = dict.fromkeys(factories, 0.0)
    cuts = cutoffs(panel, cfg, spec)
    actual_cols = [c for c in (ID, DS, Y, "demand", "price", "promo", "stockout", "festival_window")
                   if c in panel.columns]
    for cutoff in cuts:
        history = panel[panel[DS] <= cutoff]
        future = future_frame(panel, cutoff, cfg.horizon, spec)
        # only series that exist at the origin (a SKU launched after the cutoff cannot be forecast yet)
        future = future[future[ID].isin(set(history[ID].unique()))]
        _check_no_leak(history, future, cutoff)
        for uid, g in history.groupby(ID, sort=False):
            yh = g.sort_values(DS)[Y].to_numpy(dtype=float)
            meta_rows.append({ID: uid, "cutoff": cutoff, "scale": mase_scale(yh, spec.season_length),
                              "segment": classify(yh, spec), "n_obs": len(yh)})
        actuals = panel.loc[panel[DS].isin(future[DS].unique()) & panel[ID].isin(future[ID].unique()), actual_cols]
        for name, factory in factories.items():
            t0 = time.perf_counter()
            model = factory()
            model.fit(history)
            pred = model.predict(history, future, cfg.quantiles)
            timings[name] += time.perf_counter() - t0
            missing = {"point", *[qcol(q) for q in cfg.quantiles]} - set(pred.columns)
            if missing:
                raise AssertionError(f"{name} did not return {missing}")
            merged = pred.merge(actuals, on=[ID, DS], how="inner")
            merged.insert(0, "model", name)
            merged.insert(2, "cutoff", cutoff)
            fc_frames.append(merged)
            log.info("backtest.fold", model=name, cutoff=str(cutoff.date()), rows=len(merged),
                     seconds=round(timings[name], 2))
    return BacktestResult(forecasts=pd.concat(fc_frames, ignore_index=True), meta=pd.DataFrame(meta_rows),
                          timings=timings, cutoffs=cuts)


def scored_rows(result: BacktestResult) -> pd.DataFrame:
    """Forecast rows joined with per-block scale/segment, censored days removed."""
    df = result.forecasts.merge(result.meta, on=[ID, "cutoff"], how="left")
    if "stockout" in df.columns:
        df = df[df["stockout"] == 0]
    return df


def model_names(result: BacktestResult) -> Sequence[str]:
    return list(dict.fromkeys(result.forecasts["model"]))
