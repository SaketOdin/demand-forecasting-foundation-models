import pandas as pd
import pytest
from fastapi.testclient import TestClient

from dff.config import Settings
from dff.container import build_container
from dff.serving.api import create_app


@pytest.fixture()
def client(tiny_panel, fitted_lgbm, tmp_path):
    s = Settings(work_dir=tmp_path, max_horizon=56)
    c = build_container(s, panel=tiny_panel, model=fitted_lgbm,
                        model_meta={"name": "lightgbm", "version": "v0001", "freq": "D"})
    return TestClient(create_app(s, c))


def _sid(tiny_panel, archetype="smooth"):
    return tiny_panel[tiny_panel["archetype"] == archetype]["unique_id"].iloc[0]


def test_health_ready_metrics(client):
    assert client.get("/healthz").json() == {"status": "ok"}
    r = client.get("/readyz").json()
    assert r["model"] == "lightgbm" and r["version"] == "v0001" and r["series"] == 6
    assert "dff_http_requests_total" in client.get("/metrics").text


def test_forecast(client, tiny_panel):
    sid = _sid(tiny_panel)
    r = client.post("/forecast", json={"series_id": sid, "horizon": 14, "quantiles": [0.9, 0.1, 0.5]})
    assert r.status_code == 200
    body = r.json()
    assert body["horizon"] == 14 and len(body["forecast"]) == 14
    first = body["forecast"][0]
    assert first["quantiles"]["q0.1"] <= first["quantiles"]["q0.5"] <= first["quantiles"]["q0.9"]
    last = tiny_panel[tiny_panel["unique_id"] == sid]["ds"].max()
    assert first["ds"] == str((last + pd.Timedelta(days=1)).date())


def test_forecast_errors(client, tiny_panel):
    assert client.post("/forecast", json={"series_id": "nope", "horizon": 7}).status_code == 404
    sid = _sid(tiny_panel)
    assert client.post("/forecast", json={"series_id": sid, "horizon": 500}).status_code == 422
    assert client.post("/forecast", json={"series_id": sid, "quantiles": [1.5]}).status_code == 422


def test_promo_plan_raises_forecast(client, tiny_panel):
    sid = _sid(tiny_panel)
    last = tiny_panel[tiny_panel["unique_id"] == sid]["ds"].max()
    price = float(tiny_panel[tiny_panel["unique_id"] == sid]["price"].iloc[-1])
    plan = [{"ds": str((last + pd.Timedelta(days=d)).date()), "promo": 1, "discount": 0.3, "price": price * 0.7}
            for d in range(1, 8)]
    base = client.post("/forecast", json={"series_id": sid, "horizon": 7}).json()
    promo = client.post("/forecast", json={"series_id": sid, "horizon": 7, "plan": plan}).json()
    assert sum(p["point"] for p in promo["forecast"]) > sum(p["point"] for p in base["forecast"])


def test_narrative_uses_fake_writer(client, tiny_panel):
    r = client.post("/forecast/narrative", json={"series_id": _sid(tiny_panel), "horizon": 14})
    assert r.status_code == 200
    body = r.json()
    assert body["provider"] == "template" and "units expected" in body["narrative"]
    assert body["drivers"]["horizon_days"] == 14


def test_actuals_close_the_loop(client, tiny_panel):
    sid = _sid(tiny_panel)
    fc = client.post("/forecast", json={"series_id": sid, "horizon": 7}).json()["forecast"]
    actuals = [{"series_id": sid, "ds": p["ds"], "y": p["point"] + 1} for p in fc]
    assert client.post("/actuals", json={"actuals": actuals}).json() == {"received": 7, "matched": 7}
    acc = client.get("/monitoring/accuracy").json()
    assert acc["matched"] == 7 and acc["recent_wape"] > 0


def test_not_ready_without_artifact(tmp_path):
    s = Settings(work_dir=tmp_path)
    app = create_app(s)
    assert TestClient(app).get("/readyz").status_code == 503
