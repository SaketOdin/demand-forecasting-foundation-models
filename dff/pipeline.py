"""End-to-end workflows shared by the CLI, the CI gate and tests."""

from __future__ import annotations

import platform
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import structlog

from dff import __version__
from dff.data.schema import DAILY, DS, ID, MONTHLY, FreqSpec, future_frame
from dff.data.synthetic import SyntheticConfig, generate
from dff.evaluation.backtest import BacktestConfig, BacktestResult, ModelFactory, run_backtest
from dff.evaluation.report import build_report
from dff.models import make_model
from dff.monitoring.accuracy import AccuracyReport, ForecastMonitor
from dff.ports import ArtifactStore

log = structlog.get_logger()


def spec_for(panel: pd.DataFrame) -> FreqSpec:
    d = pd.Series(sorted(panel[DS].unique()[:3]))
    return MONTHLY if len(d) > 1 and (d.iloc[1] - d.iloc[0]).days > 25 else DAILY


def hardware() -> str:
    return f"{platform.system()} {platform.machine()}, CPU only, Python {platform.python_version()}"


def backtest(panel: pd.DataFrame, models: Sequence[str], n_origins: int, horizon: int | None = None,
             quantiles: Sequence[float] = (0.1, 0.25, 0.5, 0.75, 0.9), seed: int = 7,
             holding_cost_rate: float = 0.05, stockout_cost_rate: float = 0.15,
             chronos_model_id: str = "amazon/chronos-bolt-tiny", lgbm_kwargs: dict[str, Any] | None = None,
             ) -> tuple[BacktestResult, dict[str, Any]]:
    spec = spec_for(panel)
    cfg = BacktestConfig(horizon=horizon or spec.horizon, n_origins=n_origins, quantiles=tuple(quantiles))
    kw = lgbm_kwargs or {}
    def factory(m: str) -> ModelFactory:
        return lambda: make_model(m, spec, seed=seed, chronos_model_id=chronos_model_id,
                                  **(kw if m == "lightgbm" else {}))

    factories = {m: factory(m) for m in models}
    result = run_backtest(panel, factories, cfg, spec)
    report = build_report(result, cfg.quantiles, holding_cost_rate, stockout_cost_rate)
    report.update({"horizon": cfg.horizon, "freq": spec.freq, "seed": seed, "hardware": hardware()})
    return result, report


@dataclass(frozen=True)
class GateResult:
    passed: bool
    mase: dict[str, float]
    margin: float
    message: str


def quality_gate(seed: int = 7, min_improvement: float = 0.05, candidate: str = "lightgbm",
                 extra_models: Sequence[str] = ()) -> GateResult:
    """Tiny fixed-seed backtest: the candidate must beat seasonal-naive MASE by ``min_improvement``."""
    panel = generate(SyntheticConfig(seed=seed, n_stores=2, skus_per_category=2, n_days=500))
    models = ["seasonal_naive", candidate, *[m for m in extra_models if m not in ("seasonal_naive", candidate)]]
    _, rep = backtest(panel, models, n_origins=2, horizon=14, seed=seed,
                      lgbm_kwargs={"n_estimators": 150, "horizon": 14})
    mase = {m: float(rep["overall"][m]["mase"]) for m in models}
    threshold = mase["seasonal_naive"] * (1 - min_improvement)
    passed = mase[candidate] < threshold
    msg = (f"{candidate} MASE {mase[candidate]:.3f} vs seasonal-naive {mase['seasonal_naive']:.3f} "
           f"(must be < {threshold:.3f}): {'PASS' if passed else 'FAIL'}")
    return GateResult(passed, mase, min_improvement, msg)


def train_and_register(panel: pd.DataFrame, store: ArtifactStore, model_name: str = "lightgbm", seed: int = 7,
                       dataset: str = "synthetic", horizon: int = 56, extra_meta: dict[str, Any] | None = None,
                       ) -> tuple[str, dict[str, Any]]:
    spec = spec_for(panel)
    kwargs: dict[str, Any] = {"horizon": horizon} if model_name == "lightgbm" else {}
    model = make_model(model_name, spec, seed=seed, **kwargs)
    model.fit(panel)
    meta: dict[str, Any] = {
        "freq": spec.freq, "dataset": dataset, "seed": seed,
        "trained_through": str(pd.Timestamp(panel[DS].max()).date()),
        "n_series": int(panel[ID].nunique()), "n_train_rows": int(getattr(model, "n_train_rows", 0)),
        "trained_horizon": horizon, "package_version": __version__, "hardware": hardware(),
        **(extra_meta or {}),
    }
    fi = getattr(model, "feature_importance", None)
    if callable(fi):
        meta["feature_importance_top10"] = dict(list(fi().items())[:10])
    version = store.save(model_name, model, meta)
    return version, meta


def monitor_replay(seed: int = 7, weeks: int = 16, break_days_before_end: int = 56, log_path: Path | None = None,
                   ) -> tuple[AccuracyReport, list[dict[str, Any]]]:
    """Simulate production: freeze a model, forecast week by week, ingest actuals, watch the error.

    The synthetic data has a structural break (store S0 loses 40 % of demand ``break_days_before_end``
    days before the end), which the frozen model has never seen. The monitor is checked after every
    week, as a scheduled job would, and the alert timeline is returned with the final report.
    """
    panel = generate(SyntheticConfig(seed=seed, n_stores=2, skus_per_category=3, structural_break=True,
                                     break_days_before_end=break_days_before_end, break_multiplier=0.6))
    end = pd.Timestamp(panel[DS].max())
    start = end - pd.Timedelta(days=7 * weeks)
    model = make_model("lightgbm", DAILY, seed=seed, n_estimators=150, horizon=7)
    model.fit(panel[panel[DS] <= start])
    monitor = ForecastMonitor(log_path, window_days=14, tolerance=0.25, bias_tolerance=0.2)
    break_date = end - pd.Timedelta(days=break_days_before_end)
    timeline: list[dict[str, Any]] = []
    for k in range(weeks):
        origin = start + pd.Timedelta(days=7 * k)
        history = panel[panel[DS] <= origin]
        fut = future_frame(panel, origin, 7, DAILY)
        fc = model.predict(history, fut, [0.5])
        monitor.log_forecasts(fc, "lightgbm", "frozen")
        actual = panel[(panel[DS] > origin) & (panel[DS] <= origin + pd.Timedelta(days=7))]
        monitor.ingest_actuals(actual[[ID, DS, "y"]])
        week_end = origin + pd.Timedelta(days=7)
        rep = monitor.report(as_of=week_end)
        timeline.append({"week_ending": str(week_end.date()), "after_break": bool(week_end > break_date),
                         "recent_wape": None if rep.recent_wape is None else round(rep.recent_wape, 3),
                         "recent_bias": None if rep.recent_bias is None else round(rep.recent_bias, 3),
                         "alert": rep.drift, "reasons": rep.reasons})
    return monitor.report(), timeline
