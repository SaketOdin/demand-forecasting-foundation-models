"""Business metric: simulated inventory cost of acting on each model's forecasts.

A deliberately simple daily newsvendor: for each SKU-day the planner stocks ``Q`` units; unsold
units cost ``h = holding_cost_rate * price`` and unmet demand costs ``p = stockout_cost_rate * price``
(lost margin and goodwill). There is no carry-over between days and no lead time -- enough to compare
forecasts, not a replenishment optimiser.

Two policies per model:

* ``quantile`` -- stock the critical-ratio quantile ``tau = p / (p + h)`` of the forecast
  distribution (the newsvendor optimum when the forecast distribution is right);
* ``point``    -- stock the point forecast (what you do with a point-only model).

Costs are charged against *true* demand: the latent ``demand`` column on synthetic data (so stockout
censoring does not flatter anyone), observed ``y`` on public data.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from dff.data.schema import qcol
from dff.models.base import interpolate_quantiles


def critical_ratio(holding_cost_rate: float, stockout_cost_rate: float) -> float:
    return stockout_cost_rate / (stockout_cost_rate + holding_cost_rate)


def simulate(rows: pd.DataFrame, quantiles: Sequence[float], holding_cost_rate: float,
             stockout_cost_rate: float) -> pd.DataFrame:
    """Cost per model and policy. ``rows``: model, y, (demand), price, point, q columns."""
    tau = critical_ratio(holding_cost_rate, stockout_cost_rate)
    qs = sorted(quantiles)
    demand = rows["demand"] if "demand" in rows.columns else rows["y"]
    out = []
    for model, g in rows.groupby("model", sort=False):
        d = demand.loc[g.index].to_numpy(dtype=float)
        price = g["price"].to_numpy(dtype=float)
        q_tau = interpolate_quantiles(g[[qcol(q) for q in qs]].to_numpy(dtype=float), qs, [tau])[:, 0]
        for policy, stock in (("quantile", np.ceil(q_tau)), ("point", np.round(g["point"].to_numpy()))):
            over = np.maximum(stock - d, 0.0)
            under = np.maximum(d - stock, 0.0)
            holding = float((holding_cost_rate * price * over).sum())
            stockout = float((stockout_cost_rate * price * under).sum())
            served = float(np.minimum(stock, d).sum())
            out.append({"model": model, "policy": policy, "holding_cost": holding, "stockout_cost": stockout,
                        "total_cost": holding + stockout,
                        "fill_rate": served / float(d.sum()) if d.sum() > 0 else float("nan")})
    res = pd.DataFrame(out)
    base = res[(res["model"] == "seasonal_naive") & (res["policy"] == "quantile")]["total_cost"]
    if len(base):
        res["vs_seasonal_naive"] = res["total_cost"] / float(base.iloc[0]) - 1.0
    res.attrs["critical_ratio"] = tau
    return res
