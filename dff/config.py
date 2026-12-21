"""Typed configuration loaded from environment variables (12-factor, prefix ``DFF_``)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

Effort = Literal["low", "medium", "high", "xhigh", "max"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="DFF_", extra="ignore")

    env: Literal["dev", "test", "prod"] = "dev"
    service_name: str = "demand-forecasting-foundation-models"

    # --- Working directory for generated data, versioned model artifacts, reports and monitoring logs.
    work_dir: Path = Path(".dff")
    seed: int = 7

    # --- Serving: which artifact to load (model name under <work_dir>/artifacts) and default quantiles.
    serve_model: str = "lightgbm"
    serve_version: str = "latest"
    default_quantiles: tuple[float, ...] = (0.1, 0.5, 0.9)
    max_horizon: int = 56

    # --- Foundation model (zero-shot). Tiny/small Chronos-Bolt variants run fine on CPU.
    chronos_model_id: str = "amazon/chronos-bolt-tiny"
    chronos_device: str = "cpu"

    # --- Inventory simulation: per-unit costs as a fraction of the unit price, per day.
    holding_cost_rate: float = 0.05
    stockout_cost_rate: float = 0.15

    # --- Accuracy monitoring: alert when recent WAPE exceeds reference WAPE by this relative margin.
    monitor_window_days: int = 14
    monitor_tolerance: float = 0.25

    # --- Forecast narrative. "fake" is deterministic and offline; "claude" calls the API.
    llm_provider: Literal["fake", "claude"] = "fake"
    llm_model: str = "claude-opus-5-5"
    llm_effort: Effort = "low"
    llm_max_tokens: int = 2000

    @property
    def data_path(self) -> Path:
        return self.work_dir / "data" / "panel.parquet"

    @property
    def artifacts_dir(self) -> Path:
        return self.work_dir / "artifacts"

    @property
    def reports_dir(self) -> Path:
        return self.work_dir / "reports"

    @property
    def monitor_log(self) -> Path:
        return self.work_dir / "monitoring" / "forecast_log.jsonl"


@lru_cache
def get_settings() -> Settings:
    return Settings()
