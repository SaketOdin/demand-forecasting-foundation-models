"""Composition root: the one place that picks concrete adapters from settings."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd
import structlog

from dff.config import Settings
from dff.data.schema import DAILY
from dff.llm.narrative import make_writer
from dff.models.naive import SeasonalNaive
from dff.monitoring.accuracy import ForecastMonitor
from dff.ports import Forecaster, NarrativeWriter
from dff.registry.artifacts import LocalArtifactStore
from dff.serving.service import ForecastService

log = structlog.get_logger()


@dataclass
class Container:
    settings: Settings
    store: LocalArtifactStore
    service: ForecastService
    ready: bool


def load_model(settings: Settings, store: LocalArtifactStore) -> tuple[Forecaster, dict[str, Any], bool]:
    """The configured artifact, or an unfitted seasonal-naive fallback (reported as not ready)."""
    try:
        model, meta = store.load(settings.serve_model, settings.serve_version)
        return model, meta, True
    except FileNotFoundError as exc:
        log.warning("model.fallback", reason=str(exc), fallback="seasonal_naive")
        return SeasonalNaive(DAILY), {"name": "seasonal_naive", "version": "fallback", "freq": "D"}, False


def build_container(settings: Settings, *, panel: pd.DataFrame | None = None, model: Forecaster | None = None,
                    model_meta: dict[str, Any] | None = None, writer: NarrativeWriter | None = None,
                    persist_monitor: bool = True) -> Container:
    """Overrides are how tests inject a small panel, a fitted model or a fake LLM."""
    store = LocalArtifactStore(settings.artifacts_dir)
    if panel is None:
        panel = pd.read_parquet(settings.data_path) if settings.data_path.exists() else pd.DataFrame(
            columns=["unique_id", "ds", "y"])
    ready = True
    if model is None:
        model, model_meta, ready = load_model(settings, store)
    meta = model_meta or {"name": getattr(model, "name", "custom"), "version": "injected", "freq": "D"}
    monitor = ForecastMonitor(settings.monitor_log if persist_monitor else None, settings.monitor_window_days,
                              settings.monitor_tolerance)
    writer = writer or make_writer(settings.llm_provider, settings.llm_model, settings.llm_effort,
                                   settings.llm_max_tokens)
    service = ForecastService(panel=panel, model=model, model_meta=meta, monitor=monitor, writer=writer,
                              max_horizon=settings.max_horizon)
    return Container(settings=settings, store=store, service=service, ready=ready and len(panel) > 0)
