# syntax=docker/dockerfile:1.7
# Forecast API image (LightGBM + baselines; no torch). Multi-stage: wheels built once, slim non-root runtime.
# The image trains a small seeded artifact at build time so it starts ready; mount /data to serve your own.

# ---- build stage ----
FROM python:3.12-slim AS builder
WORKDIR /build
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
COPY pyproject.toml README.md ./
COPY dff ./dff
RUN pip wheel --wheel-dir /wheels .

# ---- runtime stage ----
FROM python:3.12-slim AS runtime
# LightGBM needs the OpenMP runtime, which the slim image does not ship.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 \
    DFF_ENV=prod DFF_WORK_DIR=/data NUMBA_CACHE_DIR=/tmp/numba
RUN useradd --create-home --uid 10001 app && mkdir /data && chown app /data
WORKDIR /srv
COPY --from=builder /wheels /wheels
RUN pip install /wheels/* && rm -rf /wheels
USER app
RUN dff generate --seed 7 && dff train --model lightgbm --horizon 56
VOLUME ["/data"]
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/healthz').status==200 else 1)"
CMD ["uvicorn", "dff.serving.api:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers"]
