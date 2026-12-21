"""Request/response models for the HTTP API."""

from __future__ import annotations

from datetime import date

from pydantic import BaseModel, Field, field_validator


class PlanDay(BaseModel):
    ds: date
    promo: int | None = Field(default=None, ge=0, le=1)
    discount: float | None = Field(default=None, ge=0.0, lt=1.0)
    price: float | None = Field(default=None, gt=0.0)


class ForecastRequest(BaseModel):
    series_id: str = Field(min_length=1, max_length=200)
    horizon: int = Field(default=28, ge=1)
    quantiles: list[float] = Field(default_factory=lambda: [0.1, 0.5, 0.9], max_length=19)
    plan: list[PlanDay] = Field(default_factory=list, description="Known-future promo/price plan overrides")

    @field_validator("quantiles")
    @classmethod
    def _q_range(cls, v: list[float]) -> list[float]:
        if any(not 0.0 < q < 1.0 for q in v):
            raise ValueError("quantiles must be strictly between 0 and 1")
        return sorted(set(v))


class ForecastPoint(BaseModel):
    ds: date
    point: float
    quantiles: dict[str, float]


class ForecastResponse(BaseModel):
    series_id: str
    model: str
    model_version: str
    horizon: int
    forecast: list[ForecastPoint]


class NarrativeResponse(BaseModel):
    series_id: str
    narrative: str
    provider: str
    degraded: bool
    drivers: dict[str, object]


class Actual(BaseModel):
    series_id: str
    ds: date
    y: float = Field(ge=0.0)


class ActualsRequest(BaseModel):
    actuals: list[Actual] = Field(max_length=100_000)
