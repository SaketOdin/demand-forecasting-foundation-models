"""Model adapters implementing :class:`dff.ports.Forecaster`."""

from __future__ import annotations

from typing import Any

from dff.data.schema import FreqSpec
from dff.ports import Forecaster

AVAILABLE = ("seasonal_naive", "ets", "arima", "lightgbm", "chronos_bolt")


def make_model(name: str, spec: FreqSpec, *, seed: int = 7, chronos_model_id: str = "amazon/chronos-bolt-tiny",
               chronos_device: str = "cpu", **kwargs: Any) -> Forecaster:
    """Factory for every model by name. Heavy imports stay lazy (torch only for chronos_bolt)."""
    if name == "seasonal_naive":
        from dff.models.naive import SeasonalNaive

        return SeasonalNaive(spec)
    if name in ("ets", "arima"):
        from dff.models.stats import StatsModel

        return StatsModel(spec, kind="ets" if name == "ets" else "arima")
    if name == "lightgbm":
        from dff.models.lgbm import LightGBMDirect

        return LightGBMDirect(spec, seed=seed, **kwargs)
    if name == "chronos_bolt":
        from dff.models.chronos import ChronosBolt

        return ChronosBolt(model_id=chronos_model_id, device=chronos_device)
    raise ValueError(f"unknown model '{name}'; choose from {AVAILABLE}")
