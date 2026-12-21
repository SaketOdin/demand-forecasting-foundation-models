"""Forecast narrative for planners: why is next month's forecast what it is?

Drivers are extracted deterministically from the forecast, the history and the known-future plan
(:func:`extract_drivers`): change vs the recent run-rate, promo days and their estimated uplift,
festival/holiday days, the weekly peak, price changes and the width of the uncertainty band. The
numbers come from code; the writer only puts them into words.

Port: :class:`dff.ports.NarrativeWriter`. Adapters:

* :class:`TemplateNarrativeWriter` -- deterministic, offline; the default and what tests use;
* :class:`ClaudeNarrativeWriter` -- Claude via the official ``anthropic`` SDK.

Claude request conventions: ``claude-opus-5-5``, adaptive thinking, explicit ``output_config.effort``,
the beta endpoint with the server-side fallback beta and ``fallbacks="default"``, the system prompt
prompt-cached, no sampling parameters / prefill / forced tool choice, and ``stop_reason`` checked
(refusal, max_tokens, pause_turn) before content is used. Any failure degrades to the template.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from dff.data.schema import DS, Y, qcol

FALLBACK_BETA = "server-side-fallback-2026-07-01"
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

SYSTEM_PROMPT = """You explain demand forecasts to retail planners.

You receive a JSON object of forecast drivers for one SKU in one store: the forecast total over the
horizon, its change versus the recent run-rate, promotion days and estimated uplift, festival
(e.g. Diwali) and holiday days in the window, the weekly peak day, price changes, and how wide the
uncertainty band is.

Write 3-5 short plain-English sentences a planner can read in fifteen seconds:
- lead with the headline (expected units and the direction of change);
- explain the main drivers, most important first, in everyday language;
- mention uncertainty when the band is wide, and suggest one practical action (for example
  "check stock cover before the promo starts").

Rules: use only numbers present in the input, rounded sensibly; do not invent causes, competitors or
events; do not give financial advice. Output the narrative only."""


@dataclass(frozen=True)
class Narrative:
    text: str
    provider: str
    model: str | None = None
    stop_reason: str | None = None
    degraded: bool = False


def extract_drivers(series_id: str, history: pd.DataFrame, future: pd.DataFrame, forecast: pd.DataFrame,
                    feature_importance: dict[str, float] | None = None) -> dict[str, Any]:
    h = len(forecast)
    hist = history.sort_values(DS)
    recent = hist[Y].tail(h).to_numpy(dtype=float)
    total = float(forecast["point"].sum())
    recent_total = float(recent.sum()) * (h / max(len(recent), 1))
    fut = future.sort_values(DS).reset_index(drop=True)
    fc = forecast.sort_values(DS).reset_index(drop=True)
    d: dict[str, Any] = {
        "series_id": series_id,
        "horizon_days": h,
        "start": str(pd.Timestamp(fc[DS].iloc[0]).date()),
        "end": str(pd.Timestamp(fc[DS].iloc[-1]).date()),
        "forecast_units": round(total, 1),
        "recent_units_same_length": round(recent_total, 1),
        "change_vs_recent_pct": round(100 * (total / recent_total - 1), 1) if recent_total > 0 else None,
    }
    promo = fut["promo"].to_numpy() == 1 if "promo" in fut else np.zeros(h, dtype=bool)
    d["promo_days"] = int(promo.sum())
    if promo.any():
        d["avg_discount_pct"] = round(100 * float(fut.loc[promo, "discount"].mean()), 1)
        if (~promo).any():
            base = float(fc.loc[~promo, "point"].mean())
            d["promo_uplift_pct"] = round(100 * (float(fc.loc[promo, "point"].mean()) / base - 1), 1) if base > 0 \
                else None
    if "festival_window" in fut:
        d["festival_days"] = int(fut["festival_window"].sum())
    if "is_holiday" in fut:
        d["holiday_days"] = int(fut["is_holiday"].sum())
    if h >= 7:
        by_dow = fc.groupby(pd.to_datetime(fc[DS]).dt.dayofweek)["point"].mean()
        if by_dow.max() > 0:
            d["peak_weekday"] = WEEKDAYS[int(by_dow.idxmax())]
            d["peak_vs_avg_pct"] = round(100 * (float(by_dow.max()) / float(by_dow.mean()) - 1), 1)
    if "price" in fut and "price" in hist and len(hist):
        ref = float(hist["price"].tail(28).mean())
        planned = float(fut["price"].mean())
        if ref > 0 and abs(planned / ref - 1) > 0.01:
            d["price_change_pct"] = round(100 * (planned / ref - 1), 1)
    lo, hi = qcol(0.1), qcol(0.9)
    if lo in fc and hi in fc and total > 0:
        d["band_width_pct_of_forecast"] = round(100 * float((fc[hi] - fc[lo]).sum()) / total, 1)
    if feature_importance:
        d["top_model_features"] = list(feature_importance)[:5]
    return d


class TemplateNarrativeWriter:
    """Deterministic, offline. Used by default and in tests."""

    def write(self, drivers: dict[str, Any]) -> Narrative:
        d = drivers
        parts = [f"{d['series_id']}: about {d['forecast_units']:,.0f} units expected from {d['start']} to "
                 f"{d['end']}"]
        chg = d.get("change_vs_recent_pct")
        if chg is not None:
            parts[0] += f", {'up' if chg >= 0 else 'down'} {abs(chg):.0f}% on the recent run-rate."
        else:
            parts[0] += "."
        if d.get("promo_days"):
            s = f"{d['promo_days']} promo day(s) at ~{d.get('avg_discount_pct', 0):.0f}% off"
            if d.get("promo_uplift_pct") is not None:
                s += f" lift daily demand by about {d['promo_uplift_pct']:.0f}%"
            parts.append(s + ".")
        if d.get("festival_days"):
            parts.append(f"The Diwali shopping window covers {d['festival_days']} day(s) of the horizon.")
        if d.get("peak_weekday"):
            parts.append(f"Demand peaks on {d['peak_weekday']}s (+{d.get('peak_vs_avg_pct', 0):.0f}% vs average).")
        if d.get("price_change_pct") is not None:
            parts.append(f"Planned price is {d['price_change_pct']:+.0f}% vs the last four weeks.")
        if (d.get("band_width_pct_of_forecast") or 0) > 100:
            parts.append("Uncertainty is high; keep safety stock rather than ordering to the point forecast.")
        return Narrative(text=" ".join(parts), provider="template")


class ClaudeNarrativeWriter:
    def __init__(self, model: str = "claude-opus-5-5", effort: str = "low", max_tokens: int = 2000,
                 client: Any | None = None) -> None:
        self.model = model
        self.effort = effort
        self.max_tokens = max_tokens
        if client is None:
            from anthropic import Anthropic  # lazy: offline runs never import the SDK

            client = Anthropic()  # reads ANTHROPIC_API_KEY from the environment
        self._client: Any = client
        self._fallback = TemplateNarrativeWriter()

    def _degraded(self, drivers: dict[str, Any], stop: str | None, model: str | None = None) -> Narrative:
        return Narrative(text=self._fallback.write(drivers).text, provider="template", model=model,
                         stop_reason=stop, degraded=True)

    def write(self, drivers: dict[str, Any]) -> Narrative:
        try:
            message = self._client.beta.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                thinking={"type": "adaptive"},
                output_config={"effort": self.effort},
                betas=[FALLBACK_BETA],
                fallbacks="default",
                system=[{"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}],
                messages=[{"role": "user", "content": f"<drivers>\n{json.dumps(drivers, indent=1)}\n</drivers>"}],
            )
        except Exception as exc:  # network / auth / rate limit after SDK retries -> template
            return self._degraded(drivers, f"error:{type(exc).__name__}")
        stop = getattr(message, "stop_reason", None)
        if stop in ("refusal", "pause_turn"):
            # refusal: nothing usable; pause_turn only happens with server tools, which we do not use
            return self._degraded(drivers, stop, self.model)
        text = "".join(b.text for b in message.content if getattr(b, "type", None) == "text").strip()
        if not text:
            return self._degraded(drivers, stop, self.model)
        if stop == "max_tokens":
            text += " [truncated]"
        return Narrative(text=text, provider="claude", model=str(getattr(message, "model", self.model)),
                         stop_reason=stop, degraded=stop != "end_turn")


def make_writer(provider: str, model: str, effort: str, max_tokens: int) -> TemplateNarrativeWriter | \
        ClaudeNarrativeWriter:
    if provider == "claude":
        return ClaudeNarrativeWriter(model=model, effort=effort, max_tokens=max_tokens)
    return TemplateNarrativeWriter()
