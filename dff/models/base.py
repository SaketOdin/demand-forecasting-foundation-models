"""Shared helpers for model adapters."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from dff.data.schema import DS, ID, FreqSpec, qcol


def finalize(df: pd.DataFrame, quantiles: Sequence[float]) -> pd.DataFrame:
    """Clip to >= 0 and make quantiles non-crossing (sorted across levels)."""
    qs = sorted(quantiles)
    cols = [qcol(q) for q in qs]
    out = df.copy()
    out["point"] = out["point"].clip(lower=0.0)
    if cols:
        out[cols] = np.sort(np.clip(out[cols].to_numpy(dtype=float), 0.0, None), axis=1)
    return out[[ID, DS, "point", *cols]].reset_index(drop=True)


def interpolate_quantiles(values: np.ndarray, levels: Sequence[float], wanted: Sequence[float]) -> np.ndarray:
    """Linear interpolation of quantile forecasts ``values[n, len(levels)]`` to other levels.

    Levels outside the trained range are clamped to the nearest trained quantile.
    """
    lv = np.asarray(levels, dtype=float)
    order = np.argsort(lv)
    lv, vals = lv[order], np.sort(values[:, order], axis=1)
    out = np.empty((values.shape[0], len(wanted)))
    for j, q in enumerate(wanted):
        out[:, j] = [np.interp(q, lv, row) for row in vals]
    return out


def steps_between(origin: pd.Series, target: pd.Series, spec: FreqSpec) -> np.ndarray:
    """Forecast step ``h`` (1 = first step after the origin) for daily or monthly data."""
    if spec.freq == "D":
        return ((target - origin) / pd.Timedelta(days=1)).to_numpy().astype(int)
    o, t = pd.to_datetime(origin), pd.to_datetime(target)
    return ((t.dt.year - o.dt.year) * 12 + (t.dt.month - o.dt.month)).to_numpy().astype(int)
