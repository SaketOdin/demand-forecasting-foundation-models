"""Forecast-accuracy monitoring: log what was served, match actuals as they arrive, watch the error.

Demand models rarely fail loudly; they drift. A competitor opens, a pack size changes, and the
error creeps up while the service stays green. The monitor therefore tracks *realised* error:

1. every served forecast is logged (series, target date, point, model version);
2. when actual sales arrive they are matched to the logged forecasts;
3. ``report`` computes WAPE per period and compares the most recent ``window`` days of target
   dates with the first ``window`` days (the reference). An alert fires when
   ``recent_wape > reference_wape * (1 + tolerance)`` or when the recent bias
   (``sum(f - y) / sum(y)``) exceeds ``bias_tolerance`` in either direction -- a level shift often
   shows up as bias before it moves WAPE much.

Storage is a JSONL append log so the monitor survives restarts; swap it for a table in production.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd


@dataclass(frozen=True)
class AccuracyReport:
    matched: int
    reference_wape: float | None
    recent_wape: float | None
    recent_bias: float | None
    drift: bool
    reasons: list[str]
    by_period: list[dict[str, Any]]

    def as_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


class ForecastMonitor:
    def __init__(self, log_path: Path | None = None, window_days: int = 14, tolerance: float = 0.25,
                 bias_tolerance: float = 0.2) -> None:
        self.log_path = log_path
        self.window_days = window_days
        self.tolerance = tolerance
        self.bias_tolerance = bias_tolerance
        self._forecasts: dict[tuple[str, str], dict[str, Any]] = {}
        self._actuals: dict[tuple[str, str], float] = {}
        if log_path is not None and log_path.exists():
            for line in log_path.read_text(encoding="utf-8").splitlines():
                rec = json.loads(line)
                self._apply(rec)

    def _apply(self, rec: dict[str, Any]) -> None:
        key = (rec["unique_id"], rec["ds"])
        if rec["kind"] == "forecast":
            self._forecasts[key] = rec
        else:
            self._actuals[key] = float(rec["y"])

    def _append(self, recs: list[dict[str, Any]]) -> None:
        for r in recs:
            self._apply(r)
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as fh:
                for r in recs:
                    fh.write(json.dumps(r) + "\n")

    def log_forecasts(self, forecasts: pd.DataFrame, model: str, version: str) -> None:
        self._append([{"kind": "forecast", "unique_id": str(r.unique_id), "ds": str(pd.Timestamp(r.ds).date()),
                       "point": float(r.point), "model": model, "version": version}
                      for r in forecasts.itertuples(index=False)])

    def ingest_actuals(self, actuals: pd.DataFrame) -> int:
        recs = [{"kind": "actual", "unique_id": str(r.unique_id), "ds": str(pd.Timestamp(r.ds).date()),
                 "y": float(r.y)} for r in actuals.itertuples(index=False)]
        self._append(recs)
        return sum((r["unique_id"], r["ds"]) in self._forecasts for r in recs)

    def matched_frame(self) -> pd.DataFrame:
        rows = [{"unique_id": k[0], "ds": pd.Timestamp(k[1]), "point": f["point"], "y": self._actuals[k],
                 "version": f.get("version", "")}
                for k, f in self._forecasts.items() if k in self._actuals]
        return pd.DataFrame(rows, columns=["unique_id", "ds", "point", "y", "version"])

    def report(self, period: str = "W", as_of: pd.Timestamp | None = None) -> AccuracyReport:
        """Accuracy over matched forecasts; ``as_of`` replays what the monitor knew at that date."""
        df = self.matched_frame()
        if as_of is not None and not df.empty:
            df = df[df["ds"] <= as_of]
        if df.empty:
            return AccuracyReport(0, None, None, None, False, [], [])
        df["abs_err"] = (df["point"] - df["y"]).abs()
        df["err"] = df["point"] - df["y"]
        per = (df.groupby(df["ds"].dt.to_period(period))
                 .agg(abs_err=("abs_err", "sum"), err=("err", "sum"), y=("y", "sum"), n=("y", "size")))
        by_period = [{"period": str(p), "wape": (r.abs_err / r.y) if r.y > 0 else None,
                      "bias": (r.err / r.y) if r.y > 0 else None, "n": int(r.n)} for p, r in per.iterrows()]
        start, end = df["ds"].min(), df["ds"].max()
        w = pd.Timedelta(days=self.window_days)
        ref = df[df["ds"] < start + w]
        rec = df[df["ds"] > end - w]

        def wape(d: pd.DataFrame) -> float | None:
            return float(d["abs_err"].sum() / d["y"].sum()) if d["y"].sum() > 0 else None

        ref_w, rec_w = wape(ref), wape(rec)
        bias = float(rec["err"].sum() / rec["y"].sum()) if rec["y"].sum() > 0 else None
        overlap = end - start < 2 * w
        reasons: list[str] = []
        if not overlap and ref_w is not None and rec_w is not None and rec_w > ref_w * (1 + self.tolerance):
            reasons.append(f"recent WAPE {rec_w:.3f} > reference {ref_w:.3f} x {1 + self.tolerance:.2f}")
        if not overlap and bias is not None and abs(bias) > self.bias_tolerance:
            reasons.append(f"recent bias {bias:+.3f} beyond +/-{self.bias_tolerance:.2f}")
        return AccuracyReport(len(df), ref_w, rec_w, bias, bool(reasons), reasons, by_period)
