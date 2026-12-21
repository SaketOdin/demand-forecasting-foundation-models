"""Seasonal-naive baseline with empirical quantiles.

Point forecast: the value one season ago (``y[t+h-m*ceil(h/m)]``). Quantiles: the empirical
distribution of past seasonal differences ``y[t] - y[t-m]``, widened by ``sqrt(k)`` for the
``k``-th season ahead (the random-walk-in-seasons assumption).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from dff.data.schema import DS, ID, FreqSpec, Y, qcol
from dff.models.base import finalize


class SeasonalNaive:
    def __init__(self, spec: FreqSpec, residual_window: int = 365) -> None:
        self.spec = spec
        self.residual_window = residual_window
        self.name = "seasonal_naive"

    def fit(self, history: pd.DataFrame) -> None:  # local, nothing to learn up front
        return None

    def predict(self, history: pd.DataFrame, future: pd.DataFrame, quantiles: Sequence[float]) -> pd.DataFrame:
        m = self.spec.season_length
        hist = {uid: g.sort_values(DS)[Y].to_numpy(dtype=float) for uid, g in history.groupby(ID, sort=False)}
        out = []
        for uid, fut in future.groupby(ID, sort=False):
            fut = fut.sort_values(DS)
            y = hist.get(uid, np.zeros(1))
            h = np.arange(1, len(fut) + 1)
            if len(y) >= m:
                k = np.ceil(h / m).astype(int)
                point = y[len(y) - 1 + h - m * k]
                diffs = (y[m:] - y[:-m])[-self.residual_window:]
            else:  # shorter than a season: repeat the mean
                k = h
                point = np.full(len(h), y.mean())
                diffs = np.diff(y) if len(y) > 1 else np.zeros(1)
            if len(diffs) == 0:
                diffs = np.zeros(1)
            row = pd.DataFrame({ID: uid, DS: fut[DS].to_numpy(), "point": point})
            for q in quantiles:
                row[qcol(q)] = point + np.quantile(diffs, q) * np.sqrt(k)
            out.append(row)
        return finalize(pd.concat(out, ignore_index=True), quantiles)
