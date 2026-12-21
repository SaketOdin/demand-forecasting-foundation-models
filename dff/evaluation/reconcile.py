"""Hierarchical reconciliation: total -> store -> store x category -> SKU.

Base forecasts are produced independently for every node (by any :class:`Forecaster`; ETS by
default because local models are natural for aggregates). They are usually *incoherent*: the store
forecast is not the sum of its SKUs. Two reconciliations make them coherent:

* **bottom-up** -- keep the SKU forecasts, sum them up the tree;
* **MinT (WLS, structural scaling)** -- ``y~ = S (S' W^-1 S)^-1 S' W^-1 y^`` with ``W`` diagonal and
  proportional to the number of SKUs under each node. It uses information from every level and
  needs no residual covariance estimate, which keeps it robust on short backtests. Full MinT with a
  shrunk residual covariance is the natural next step and is not implemented.

Only point forecasts are reconciled; quantiles do not add up linearly.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from dff.data.schema import DS, ID, FreqSpec, Y, future_frame
from dff.ports import Forecaster


def aggregate(panel: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """All hierarchy nodes as series, and the summing matrix ``S`` (nodes x bottom SKUs)."""
    bottom = sorted(panel[ID].unique())
    info = panel.drop_duplicates(ID).set_index(ID)
    nodes: dict[str, list[str]] = {"total": bottom}
    for store, g in info.groupby("store"):
        nodes[f"{store}"] = sorted(g.index)
    for (store, cat), g in info.groupby(["store", "category"]):
        nodes[f"{store}/{cat}"] = sorted(g.index)
    for b in bottom:
        nodes[b] = [b]
    S = pd.DataFrame(0.0, index=list(nodes), columns=bottom)
    for name, members in nodes.items():
        S.loc[name, members] = 1.0
    frames = []
    for name, members in nodes.items():
        sub = panel[panel[ID].isin(members)]
        agg = sub.groupby(DS, as_index=False).agg(y=(Y, "sum"))
        agg[ID] = name
        frames.append(agg)
    return pd.concat(frames, ignore_index=True), S


def level_of(node: str) -> str:
    if node == "total":
        return "total"
    return {0: "store", 1: "store/category"}.get(node.count("/"), "sku")


def reconcile(base: pd.DataFrame, S: pd.DataFrame, method: str) -> pd.DataFrame:
    """``base``: index = node names, columns = forecast dates. Returns the reconciled matrix."""
    Y_hat = base.loc[S.index].to_numpy()
    Sm = S.to_numpy()
    if method == "bottom_up":
        bottom = base.loc[S.columns].to_numpy()
        return pd.DataFrame(Sm @ bottom, index=S.index, columns=base.columns)
    if method == "mint_wls":
        w_inv = 1.0 / Sm.sum(axis=1)
        StW = Sm.T * w_inv
        G = np.linalg.solve(StW @ Sm, StW)
        return pd.DataFrame(Sm @ (G @ Y_hat), index=S.index, columns=base.columns)
    raise ValueError(method)


def evaluate(panel: pd.DataFrame, model: Forecaster, cutoffs: Sequence[pd.Timestamp], horizon: int,
             spec: FreqSpec) -> pd.DataFrame:
    """WAPE (units) by hierarchy level for base / bottom-up / MinT-WLS forecasts, over all cutoffs."""
    nodes, S = aggregate(panel)
    rows = []
    for cutoff in cutoffs:
        hist = nodes[nodes[DS] <= cutoff]
        # cold-start SKUs launched after the cutoff have no history; drop them from this fold
        alive = [c for c in S.columns if c in set(hist[ID])]
        S_c = S.loc[:, alive]
        S_c = S_c[S_c.sum(axis=1) > 0]
        hist = hist[hist[ID].isin(S_c.index)]
        fut = future_frame(nodes[nodes[ID].isin(S_c.index)], cutoff, horizon, spec)
        model.fit(hist)
        pred = model.predict(hist, fut, [])
        base = pred.pivot(index=ID, columns=DS, values="point")
        actual = nodes[nodes[ID].isin(S_c.index) & nodes[DS].isin(base.columns)].pivot(index=ID, columns=DS, values=Y)
        base = base.loc[S_c.index]
        actual = actual.loc[S_c.index, base.columns]
        variants = {"base": base, "bottom_up": reconcile(base, S_c, "bottom_up"),
                    "mint_wls": reconcile(base, S_c, "mint_wls")}
        for method, mat in variants.items():
            err = (mat - actual).abs()
            for node in S_c.index:
                rows.append({"cutoff": cutoff, "method": method, "level": level_of(node),
                             "abs_err": float(err.loc[node].sum()), "actual": float(actual.loc[node].sum())})
    df = pd.DataFrame(rows)
    out = df.groupby(["level", "method"]).agg(abs_err=("abs_err", "sum"), actual=("actual", "sum")).reset_index()
    out["wape"] = out["abs_err"] / out["actual"]
    order = {"total": 0, "store": 1, "store/category": 2, "sku": 3}
    out = out.sort_values(by=["level", "method"], key=lambda s: s.map(order) if s.name == "level" else s)
    return out.pivot(index="level", columns="method", values="wape").loc[
        [lv for lv in order if lv in set(out["level"])]]
