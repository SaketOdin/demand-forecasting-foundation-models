"""FastAPI service: ``/forecast``, ``/forecast/narrative``, ``/actuals``, ``/monitoring/accuracy``."""

from __future__ import annotations

import time
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from dff.config import Settings, get_settings
from dff.container import Container, build_container
from dff.data.schema import qcol
from dff.observability import (
    ACTUALS_INGESTED,
    DRIFT_ALERT,
    FORECAST_HORIZON,
    FORECAST_LATENCY,
    FORECASTS,
    MODEL_INFO,
    REQUESTS,
    ROLLING_WAPE,
    configure_logging,
)
from dff.serving.schemas import (
    ActualsRequest,
    ForecastPoint,
    ForecastRequest,
    ForecastResponse,
    NarrativeResponse,
)
from dff.serving.service import UnknownSeries


def _plan_frame(req: ForecastRequest) -> pd.DataFrame | None:
    if not req.plan:
        return None
    rows = [{"unique_id": req.series_id, "ds": pd.Timestamp(p.ds),
             **{k: v for k, v in p.model_dump(exclude={"ds"}).items() if v is not None}} for p in req.plan]
    return pd.DataFrame(rows)


def create_app(settings: Settings | None = None, container: Container | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.env)
    c = container or build_container(settings)
    svc = c.service
    MODEL_INFO.labels(svc.model_name, svc.model_version).set(1)
    app = FastAPI(title="demand-forecasting-foundation-models", version="0.1.0")

    @app.middleware("http")
    async def count(request: Request, call_next: Any) -> Response:
        response: Response = await call_next(request)
        REQUESTS.labels(request.url.path, str(response.status_code)).inc()
        return response

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz")
    def readyz() -> dict[str, Any]:
        if not c.ready:
            raise HTTPException(503, "no trained model artifact or no data loaded")
        return {"status": "ready", "model": svc.model_name, "version": svc.model_version,
                "series": len(svc.series_ids())}

    @app.get("/metrics")
    def metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.get("/series")
    def series(limit: int = 100) -> dict[str, Any]:
        ids = svc.series_ids()
        return {"count": len(ids), "series": ids[: max(0, min(limit, 1000))]}

    @app.post("/forecast", response_model=ForecastResponse)
    def forecast(req: ForecastRequest) -> ForecastResponse:
        t0 = time.perf_counter()
        try:
            fc, _ = svc.forecast([req.series_id], req.horizon, req.quantiles, plan=_plan_frame(req))
        except UnknownSeries as exc:
            raise HTTPException(404, f"unknown series {req.series_id}") from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        FORECAST_LATENCY.observe(time.perf_counter() - t0)
        FORECASTS.labels(svc.model_name, svc.model_version).inc()
        FORECAST_HORIZON.observe(req.horizon)
        points = [ForecastPoint(ds=pd.Timestamp(r["ds"]).date(), point=round(float(r["point"]), 3),
                                quantiles={qcol(q): round(float(r[qcol(q)]), 3) for q in req.quantiles})
                  for r in fc.to_dict(orient="records")]
        return ForecastResponse(series_id=req.series_id, model=svc.model_name, model_version=svc.model_version,
                                horizon=req.horizon, forecast=points)

    @app.post("/forecast/narrative", response_model=NarrativeResponse)
    def narrative(req: ForecastRequest) -> NarrativeResponse:
        try:
            drivers, note = svc.narrative(req.series_id, req.horizon, plan=_plan_frame(req))
        except UnknownSeries as exc:
            raise HTTPException(404, f"unknown series {req.series_id}") from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        return NarrativeResponse(series_id=req.series_id, narrative=note.text, provider=note.provider,
                                 degraded=note.degraded, drivers=drivers)

    @app.post("/actuals")
    def actuals(req: ActualsRequest) -> dict[str, int]:
        df = pd.DataFrame([{"unique_id": a.series_id, "ds": pd.Timestamp(a.ds), "y": a.y} for a in req.actuals],
                          columns=["unique_id", "ds", "y"])
        matched = svc.ingest_actuals(df)
        ACTUALS_INGESTED.inc(matched)
        return {"received": len(df), "matched": matched}

    @app.get("/monitoring/accuracy")
    def accuracy() -> dict[str, Any]:
        rep = svc.monitor.report()
        if rep.recent_wape is not None:
            ROLLING_WAPE.set(rep.recent_wape)
        DRIFT_ALERT.set(1 if rep.drift else 0)
        return rep.as_dict()

    return app
