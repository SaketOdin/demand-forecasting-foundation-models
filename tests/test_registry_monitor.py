import pandas as pd
import pytest

from dff.monitoring.accuracy import ForecastMonitor
from dff.registry.artifacts import LocalArtifactStore


def test_artifact_versions(tmp_path):
    store = LocalArtifactStore(tmp_path)
    assert store.versions("m") == []
    with pytest.raises(FileNotFoundError):
        store.load("m")
    v1 = store.save("m", {"w": 1}, {"seed": 1})
    v2 = store.save("m", {"w": 2}, {"seed": 2})
    assert (v1, v2) == ("v0001", "v0002")
    model, meta = store.load("m")
    assert model == {"w": 2} and meta["version"] == "v0002" and meta["seed"] == 2
    assert store.load("m", "v0001")[0] == {"w": 1}
    with pytest.raises(FileNotFoundError):
        store.load("m", "v0009")


def _fc(days, point):
    return pd.DataFrame({"unique_id": "a", "ds": days, "point": point})


def test_monitor_matches_and_flags_drift(tmp_path):
    days = pd.date_range("2025-01-01", periods=56)
    log = tmp_path / "log.jsonl"
    mon = ForecastMonitor(log, window_days=14, tolerance=0.25)
    mon.log_forecasts(_fc(days, 10.0), "m", "v1")
    actual = [10.0 + (1 if i % 2 else -1) for i in range(42)] + [16.0] * 14  # last 2 weeks: demand jumps
    matched = mon.ingest_actuals(pd.DataFrame({"unique_id": "a", "ds": days, "y": actual}))
    assert matched == 56
    rep = mon.report()
    assert rep.reference_wape == pytest.approx(0.1)
    assert rep.recent_wape is not None and rep.recent_bias is not None
    assert rep.recent_wape > 0.3 and rep.recent_bias < 0
    assert rep.drift and len(rep.reasons) == 2
    early = mon.report(as_of=days[30])
    assert not early.drift
    # state survives a restart
    again = ForecastMonitor(log, window_days=14, tolerance=0.25)
    assert again.report().matched == 56


def test_monitor_empty_and_unmatched():
    mon = ForecastMonitor(None)
    assert mon.report().matched == 0
    n = mon.ingest_actuals(pd.DataFrame({"unique_id": ["z"], "ds": [pd.Timestamp("2025-01-01")], "y": [1.0]}))
    assert n == 0
