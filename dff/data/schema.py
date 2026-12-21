"""The long-format panel every component exchanges, and the frequency settings that go with it.

One row per (``unique_id``, ``ds``). Columns:

* ``y``        -- observed sales (censored on stockout days);
* ``price``    -- selling price that day; ``promo`` (0/1) and ``discount`` (fraction off list price);
* ``is_holiday`` / ``festival_window`` -- calendar effects known in advance;
* ``stockout`` -- 1 when the shelf ran empty, so ``y`` under-states demand (never known in advance);
* ``demand``   -- latent true demand (synthetic data only; used for the inventory simulation);
* ``store`` / ``category`` / ``sku`` -- hierarchy levels.

Columns in :data:`KNOWN_FUTURE` are the ones a planner knows for future dates (price and promo
plans, the festival calendar). Everything else about the future is hidden from models.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

ID, DS, Y = "unique_id", "ds", "y"
KNOWN_FUTURE: tuple[str, ...] = ("price", "promo", "discount", "is_holiday", "festival_window")
HIERARCHY: tuple[str, ...] = ("store", "category", "sku")
TARGET_ONLY: tuple[str, ...] = ("y", "demand", "stockout")


@dataclass(frozen=True)
class FreqSpec:
    """Frequency-dependent settings: seasonality, feature windows, default horizon."""

    freq: str  # pandas offset alias: "D" or "MS"
    season_length: int
    windows: tuple[int, ...]
    horizon: int
    cold_start_obs: int  # fewer observations than this at the forecast origin -> "cold start"

    @property
    def offset(self) -> pd.DateOffset:
        return pd.tseries.frequencies.to_offset(self.freq)


DAILY = FreqSpec(freq="D", season_length=7, windows=(7, 28, 91), horizon=28, cold_start_obs=90)
MONTHLY = FreqSpec(freq="MS", season_length=12, windows=(3, 6, 12), horizon=6, cold_start_obs=18)


def qcol(q: float) -> str:
    """Column name for a quantile forecast, e.g. ``q0.1``."""
    return f"q{q:g}"


def future_frame(panel: pd.DataFrame, cutoff: pd.Timestamp, horizon: int, spec: FreqSpec) -> pd.DataFrame:
    """Rows for the ``horizon`` steps after ``cutoff`` with known-future covariates only.

    Target columns (``y``, ``demand``, ``stockout``) are dropped here, so a model cannot read the
    future it is asked to forecast.
    """
    end = cutoff + horizon * spec.offset
    fut = panel[(panel[DS] > cutoff) & (panel[DS] <= end)]
    keep = [ID, DS, *[c for c in KNOWN_FUTURE if c in panel.columns]]
    return fut[keep].reset_index(drop=True)


def extend_future(history: pd.DataFrame, horizon: int, spec: FreqSpec,
                  overrides: pd.DataFrame | None = None) -> pd.DataFrame:
    """Build a future frame after each series' last date when no plan exists (serving).

    Price is carried forward, promo and discount default to 0, calendar flags are recomputed.
    ``overrides`` (``unique_id``, ``ds``, any known-future column) replaces those defaults.
    """
    from dff.data.calendar import calendar_flags

    rows = []
    for uid, g in history.groupby(ID, sort=False):
        last = g.sort_values(DS).iloc[-1]
        dates = pd.date_range(last[DS] + spec.offset, periods=horizon, freq=spec.freq)
        rows.append(pd.DataFrame({ID: uid, DS: dates, "price": float(last.get("price", 1.0)), "promo": 0,
                                  "discount": 0.0}))
    fut = pd.concat(rows, ignore_index=True)
    flags = calendar_flags(fut[DS]) if spec.freq == "D" else pd.DataFrame(
        {"is_holiday": 0, "festival_window": 0}, index=fut.index)
    fut = pd.concat([fut, flags.reset_index(drop=True)], axis=1)
    if overrides is not None and not overrides.empty:
        fut = fut.set_index([ID, DS])
        ov = overrides.set_index([ID, DS])
        fut.update(ov)
        fut = fut.reset_index()
    return fut
