"""Demand segmentation at the forecast origin (Syntetos-Boylan style, plus cold start).

* ``cold_start``  -- fewer than ``spec.cold_start_obs`` observations of history;
* ``intermittent`` -- average inter-demand interval (ADI) >= 1.32 (intermittent and lumpy);
* ``smooth``      -- everything else (smooth and erratic).

Classification uses history up to the origin only, so it is available at decision time.
"""

from __future__ import annotations

import numpy as np

from dff.data.schema import FreqSpec

ADI_CUTOFF = 1.32


def classify(y_hist: np.ndarray, spec: FreqSpec, lookback: int = 365) -> str:
    y = np.asarray(y_hist, dtype=float)
    if len(y) < spec.cold_start_obs:
        return "cold_start"
    recent = y[-lookback:]
    nz = int((recent > 0).sum())
    if nz == 0:
        return "intermittent"
    adi = len(recent) / nz
    return "intermittent" if adi >= ADI_CUTOFF else "smooth"
