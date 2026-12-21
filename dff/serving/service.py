"""Application service used by both the HTTP API and the batch CLI."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from dff.data.schema import DAILY, DS, ID, MONTHLY, FreqSpec, extend_future
from dff.llm.narrative import Narrative, extract_drivers
from dff.monitoring.accuracy import ForecastMonitor
from dff.ports import Forecaster, NarrativeWriter


class UnknownSeries(KeyError):
    pass


@dataclass
class ForecastService:
    panel: pd.DataFrame
    model: Forecaster
    model_meta: dict[str, Any]
    monitor: ForecastMonitor
    writer: NarrativeWriter
    max_horizon: int = 56
    _ids: set[str] = field(default_factory=set)

    def __post_init__(self) -> None:
        self._ids = set(self.panel[ID].unique()) if len(self.panel) else set()

    @property
    def spec(self) -> FreqSpec:
        return MONTHLY if self.model_meta.get("freq") == "MS" else DAILY

    @property
    def model_name(self) -> str:
        return str(self.model_meta.get("name", getattr(self.model, "name", "unknown")))

    @property
    def model_version(self) -> str:
        return str(self.model_meta.get("version", "unversioned"))

    def series_ids(self) -> list[str]:
        return sorted(self._ids)

    def _history(self, ids: Sequence[str]) -> pd.DataFrame:
        missing = [i for i in ids if i not in self._ids]
        if missing:
            raise UnknownSeries(missing[0])
        return self.panel[self.panel[ID].isin(set(ids))]

    def forecast(self, ids: Sequence[str], horizon: int, quantiles: Sequence[float],
                 plan: pd.DataFrame | None = None, log: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Forecast ``horizon`` steps after each series' last observation.

        ``plan`` optionally overrides known-future covariates (``unique_id``, ``ds``, ``promo``,
        ``discount``, ``price``); otherwise price is carried forward and no promo is assumed.
        Returns (forecast, future frame used).
        """
        if not 1 <= horizon <= self.max_horizon:
            raise ValueError(f"horizon must be between 1 and {self.max_horizon}")
        history = self._history(ids)
        future = extend_future(history, horizon, self.spec, overrides=plan)
        fc = self.model.predict(history, future, sorted(set(quantiles)))
        if log:
            self.monitor.log_forecasts(fc, self.model_name, self.model_version)
        return fc, future

    def narrative(self, series_id: str, horizon: int, plan: pd.DataFrame | None = None) -> tuple[dict[str, Any],
                                                                                                    Narrative]:
        fc, future = self.forecast([series_id], horizon, (0.1, 0.5, 0.9), plan=plan, log=False)
        importance = None
        fi = getattr(self.model, "feature_importance", None)
        if callable(fi):
            importance = fi()
        drivers = extract_drivers(series_id, self._history([series_id]), future, fc, importance)
        return drivers, self.writer.write(drivers)

    def ingest_actuals(self, actuals: pd.DataFrame) -> int:
        actuals = actuals.copy()
        actuals[DS] = pd.to_datetime(actuals[DS])
        return self.monitor.ingest_actuals(actuals)
