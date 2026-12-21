"""Turn a backtest into tables: overall, by segment, by day type, inventory cost, timings."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from dff.evaluation.backtest import BacktestResult, model_names, scored_rows
from dff.evaluation.inventory import simulate
from dff.evaluation.metrics import block_metrics, row_wape, summarize


def build_report(result: BacktestResult, quantiles: Sequence[float], holding_cost_rate: float,
                 stockout_cost_rate: float) -> dict[str, Any]:
    rows = scored_rows(result)
    blocks = block_metrics(rows, quantiles).merge(
        result.meta[["unique_id", "cutoff", "segment"]], on=["unique_id", "cutoff"], how="left")
    models = model_names(result)

    overall = {m: summarize(blocks[blocks["model"] == m], quantiles) for m in models}
    for m in models:
        overall[m]["seconds"] = round(result.timings.get(m, float("nan")), 2)

    by_segment: dict[str, dict[str, dict[str, float]]] = {}
    for seg, g in blocks.groupby("segment"):
        by_segment[str(seg)] = {m: {k: v for k, v in summarize(g[g["model"] == m], quantiles).items()
                                    if k in ("mase", "wape", "wql", "coverage", "n_blocks")}
                                for m in models if (g["model"] == m).any()}

    by_day: dict[str, dict[str, float]] = {}
    masks = {"promo_days": rows.get("promo", pd.Series(0, index=rows.index)) == 1,
             "festival_days": rows.get("festival_window", pd.Series(0, index=rows.index)) == 1}
    masks["regular_days"] = ~(masks["promo_days"] | masks["festival_days"])
    for label, mask in masks.items():
        if mask.any():
            by_day[label] = {m: row_wape(rows[mask & (rows["model"] == m)]) for m in models}

    inv = simulate(rows, quantiles, holding_cost_rate, stockout_cost_rate)
    return {
        "models": models,
        "cutoffs": [str(c.date()) for c in result.cutoffs],
        "n_series": int(result.forecasts["unique_id"].nunique()),
        "overall": overall,
        "by_segment": by_segment,
        "by_day_type": by_day,
        "inventory": inv.to_dict(orient="records"),
        "critical_ratio": inv.attrs.get("critical_ratio"),
    }


def _fmt(v: Any, pct: bool = False) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "-"
    return f"{100 * v:.1f}%" if pct else f"{v:.3f}"


def to_markdown(report: dict[str, Any], title: str) -> str:
    models = report["models"]
    lines = [f"### {title}", "",
             f"Series: {report['n_series']} | origins: {', '.join(report['cutoffs'])}", "",
             "| model | MASE (rev-wtd) | sMAPE (rev-wtd) | WAPE (rev) | wQL (~CRPS) | 80% PI coverage "
             "| fit+predict s |",
             "|---|---|---|---|---|---|---|"]
    for m in models:
        o = report["overall"][m]
        lines.append(f"| {m} | {_fmt(o['mase'])} | {_fmt(o['smape'], True)} | {_fmt(o['wape'], True)} | "
                     f"{_fmt(o.get('wql'))} | {_fmt(o.get('coverage'), True)} | {o['seconds']:.1f} |")
    lines += ["", "MASE by segment (revenue-weighted; lower is better):", "",
              "| segment | " + " | ".join(models) + " |", "|---|" + "---|" * len(models)]
    for seg, d in sorted(report["by_segment"].items()):
        n = int(next(iter(d.values()))["n_blocks"]) if d else 0
        lines.append(f"| {seg} (n={n}) | " + " | ".join(_fmt(d.get(m, {}).get("mase")) for m in models) + " |")
    if report["by_day_type"]:
        lines += ["", "WAPE by day type (revenue-weighted):", "",
                  "| days | " + " | ".join(models) + " |", "|---|" + "---|" * len(models)]
        for label, d in report["by_day_type"].items():
            lines.append(f"| {label} | " + " | ".join(_fmt(d.get(m), True) for m in models) + " |")
    lines += ["", f"Inventory simulation (critical ratio {report['critical_ratio']:.2f}; cost in price units):",
              "", "| model | policy | total cost | vs seasonal-naive | fill rate |", "|---|---|---|---|---|"]
    for r in report["inventory"]:
        lines.append(f"| {r['model']} | {r['policy']} | {r['total_cost']:,.0f} | "
                     f"{_fmt(r.get('vs_seasonal_naive'), True)} | {_fmt(r['fill_rate'], True)} |")
    return "\n".join(lines) + "\n"
