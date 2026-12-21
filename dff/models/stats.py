"""Local statistical models via statsforecast: AutoETS and AutoARIMA, one fit per series.

Prediction intervals at level ``L`` give the ``(1-L)/2`` and ``(1+L)/2`` quantiles, so a requested
quantile ``q`` maps to the lower bound of level ``100*(1-2q)`` (q < 0.5) or the upper bound of
level ``100*(2q-1)`` (q > 0.5). Series too short for the chosen model fall back to seasonal-naive
(statsforecast's ``fallback_model``).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import pandas as pd

from dff.data.schema import DS, ID, FreqSpec, Y, qcol
from dff.models.base import finalize


def _level_for(q: float) -> int:
    return round(abs(2 * q - 1) * 100)


class StatsModel:
    def __init__(self, spec: FreqSpec, kind: Literal["ets", "arima"] = "ets") -> None:
        self.spec = spec
        self.kind = kind
        self.name: str = kind

    def fit(self, history: pd.DataFrame) -> None:  # local models are fitted inside predict
        return None

    def predict(self, history: pd.DataFrame, future: pd.DataFrame, quantiles: Sequence[float]) -> pd.DataFrame:
        from statsforecast import StatsForecast
        from statsforecast.models import AutoARIMA, AutoETS, SeasonalNaive

        m = self.spec.season_length
        model = AutoETS(season_length=m) if self.kind == "ets" else AutoARIMA(season_length=m)
        levels = sorted({_level_for(q) for q in quantiles if abs(q - 0.5) > 1e-9})
        h = int(future.groupby(ID).size().max())
        sf = StatsForecast(models=[model], freq=self.spec.freq, n_jobs=1,
                           fallback_model=SeasonalNaive(season_length=m))
        fc = sf.forecast(df=history[[ID, DS, Y]], h=h, level=levels or None)
        fc = fc.reset_index() if ID not in fc.columns else fc
        name = "AutoETS" if self.kind == "ets" else "AutoARIMA"
        out = pd.DataFrame({ID: fc[ID], DS: pd.to_datetime(fc[DS]), "point": fc[name]})
        for q in quantiles:
            if abs(q - 0.5) < 1e-9:
                out[qcol(q)] = fc[name]
            else:
                side = "lo" if q < 0.5 else "hi"
                out[qcol(q)] = fc[f"{name}-{side}-{_level_for(q)}"]
        out = future[[ID, DS]].merge(out, on=[ID, DS], how="left")
        out = out.fillna(0.0)
        return finalize(out, quantiles)
