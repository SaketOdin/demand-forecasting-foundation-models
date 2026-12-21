"""Point and probabilistic forecast metrics, with revenue weighting.

Per (series, origin) block:

* **MASE** -- MAE divided by the in-sample seasonal-naive MAE of that series' history up to the
  origin (falls back to the one-step naive MAE; blocks with a zero scale are left out of MASE);
* **sMAPE** -- mean of ``2|e| / (|y| + |f|)``, with 0/0 counted as 0 (common for intermittent SKUs);
* **pinball loss** per quantile, and **interval coverage** of the outermost quantile pair.

Aggregates weight blocks by revenue (``price * actual units``) so a fast-moving TV matters more
than a slow-moving shampoo sachet:

* ``mase`` / ``smape`` -- revenue-weighted means of the block metrics (``*_unweighted`` too);
* ``wape`` -- ``sum(price*|e|) / sum(price*y)``, revenue-weighted by construction;
* ``wql`` -- weighted quantile loss ``2 * sum(price*pinball) / (|Q| * sum(price*y))`` averaged over
  the quantile grid: a standard discrete approximation of a scaled CRPS;
* ``coverage`` -- share of actuals inside the outer interval (nominal = q_high - q_low).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from dff.data.schema import qcol


def mase_scale(y_hist: np.ndarray, season_length: int) -> float:
    y = np.asarray(y_hist, dtype=float)
    if len(y) > season_length:
        s = float(np.mean(np.abs(y[season_length:] - y[:-season_length])))
        if s > 0:
            return s
    if len(y) > 1:
        s = float(np.mean(np.abs(np.diff(y))))
        if s > 0:
            return s
    return float("nan")


def pinball(y: np.ndarray, f: np.ndarray, q: float) -> np.ndarray:
    d = y - f
    return np.maximum(q * d, (q - 1) * d)


def block_metrics(df: pd.DataFrame, quantiles: Sequence[float]) -> pd.DataFrame:
    """Per (model, unique_id, cutoff) metrics. ``df`` has y, point, price, scale and q columns."""
    d = df.copy()
    d["abs_err"] = (d["y"] - d["point"]).abs()
    denom = d["y"].abs() + d["point"].abs()
    d["smape_t"] = np.where(denom > 0, 2 * d["abs_err"] / denom.where(denom > 0, 1.0), 0.0)
    d["rev_actual"] = d["price"] * d["y"]
    d["rev_abs_err"] = d["price"] * d["abs_err"]
    qs = sorted(quantiles)
    for q in qs:
        d[f"pl_{q:g}"] = d["price"] * pinball(d["y"].to_numpy(), d[qcol(q)].to_numpy(), q)
    if len(qs) >= 2:
        d["covered"] = ((d["y"] >= d[qcol(qs[0])]) & (d["y"] <= d[qcol(qs[-1])])).astype(float)
    keys = ["model", "unique_id", "cutoff"]
    agg: dict[str, tuple[str, str]] = {
        "mae": ("abs_err", "mean"), "scale": ("scale", "first"), "smape": ("smape_t", "mean"),
        "rev_actual": ("rev_actual", "sum"), "rev_abs_err": ("rev_abs_err", "sum"), "n": ("y", "size"),
        **{f"pl_{q:g}": (f"pl_{q:g}", "sum") for q in qs},
    }
    if len(qs) >= 2:
        agg["covered"] = ("covered", "sum")
    out = d.groupby(keys, sort=False).agg(**agg).reset_index()
    out["mase"] = out["mae"] / out["scale"]
    return out


def _wmean(v: pd.Series, w: pd.Series) -> float:
    ok = v.notna() & np.isfinite(v) & w.notna()
    if not ok.any():
        return float("nan")
    ws = w[ok].clip(lower=0)
    return float(np.average(v[ok], weights=ws)) if ws.sum() > 0 else float(v[ok].mean())


def summarize(blocks: pd.DataFrame, quantiles: Sequence[float]) -> dict[str, float]:
    qs = sorted(quantiles)
    w = blocks["rev_actual"]
    total_rev = float(w.sum())
    res = {
        "mase": _wmean(blocks["mase"], w),
        "mase_unweighted": float(blocks["mase"].replace([np.inf, -np.inf], np.nan).mean()),
        "smape": _wmean(blocks["smape"], w),
        "smape_unweighted": float(blocks["smape"].mean()),
        "wape": float(blocks["rev_abs_err"].sum() / total_rev) if total_rev > 0 else float("nan"),
        "n_blocks": float(len(blocks)),
    }
    if qs:
        pl = sum(float(blocks[f"pl_{q:g}"].sum()) for q in qs)
        res["wql"] = 2 * pl / (len(qs) * total_rev) if total_rev > 0 else float("nan")
    if len(qs) >= 2 and "covered" in blocks:
        res["coverage"] = float(blocks["covered"].sum() / blocks["n"].sum())
        res["coverage_nominal"] = qs[-1] - qs[0]
    return res


def row_wape(df: pd.DataFrame) -> float:
    """Revenue-weighted WAPE over arbitrary rows (used for promo-day / normal-day breakdowns)."""
    rev = float((df["price"] * df["y"]).sum())
    return float((df["price"] * (df["y"] - df["point"]).abs()).sum() / rev) if rev > 0 else float("nan")
