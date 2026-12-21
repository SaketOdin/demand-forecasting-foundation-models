"""Structured logging and Prometheus metrics."""

from __future__ import annotations

import logging
import sys

import structlog
from prometheus_client import Counter, Gauge, Histogram

LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0)

REQUESTS = Counter("dff_http_requests_total", "HTTP requests", ["route", "status"])
FORECAST_LATENCY = Histogram(
    "dff_forecast_seconds", "End-to-end /forecast latency (features + model)", buckets=LATENCY_BUCKETS
)
FORECASTS = Counter("dff_forecasts_total", "Forecasts served", ["model", "version"])
FORECAST_HORIZON = Histogram("dff_forecast_horizon_days", "Requested horizon", buckets=(1, 7, 14, 28, 56))
ACTUALS_INGESTED = Counter("dff_actuals_ingested_total", "Actuals matched against logged forecasts")
ROLLING_WAPE = Gauge("dff_rolling_wape", "WAPE of served forecasts over the recent monitoring window")
DRIFT_ALERT = Gauge("dff_accuracy_drift_alert", "1 when recent forecast error drifted above reference")
MODEL_INFO = Gauge("dff_model_loaded", "Loaded model artifact (value is always 1)", ["model", "version"])


class _StderrLogger:
    """Writes to whatever ``sys.stderr`` is *now*, so logs never pollute CLI stdout (JSON output)."""

    def msg(self, message: str) -> None:
        print(message, file=sys.stderr, flush=True)

    log = debug = info = warning = warn = error = critical = exception = fatal = msg


def _stderr_factory(*_: object) -> _StderrLogger:
    return _StderrLogger()


def configure_logging(env: str) -> None:
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    renderer = (
        structlog.processors.JSONRenderer() if env == "prod" else structlog.dev.ConsoleRenderer(colors=False)
    )
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            renderer,
        ],
        logger_factory=_stderr_factory,
    )
