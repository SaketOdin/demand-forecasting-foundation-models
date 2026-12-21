import numpy as np
import pandas as pd
import pytest

from dff.data.schema import DAILY
from dff.evaluation.metrics import block_metrics, mase_scale, pinball, row_wape, summarize
from dff.evaluation.segments import classify


def _rows(y, point, q10, q90, price=1.0, scale=1.0):
    n = len(y)
    return pd.DataFrame({"model": "m", "unique_id": "a", "cutoff": pd.Timestamp("2025-01-01"),
                         "y": y, "point": point, "q0.1": q10, "q0.9": q90, "price": price, "scale": scale,
                         "ds": pd.date_range("2025-01-02", periods=n)})


def test_mase_scale_seasonal_then_naive_fallback():
    y = np.array([1, 2, 3, 4, 5, 6, 7, 2, 3, 4, 5, 6, 7, 8], dtype=float)
    assert mase_scale(y, 7) == pytest.approx(1.0)
    assert mase_scale(np.array([1.0, 2.0, 3.0]), 7) == pytest.approx(1.0)
    assert np.isnan(mase_scale(np.zeros(20), 7))


def test_pinball():
    assert pinball(np.array([10.0]), np.array([8.0]), 0.9)[0] == pytest.approx(1.8)
    assert pinball(np.array([10.0]), np.array([12.0]), 0.9)[0] == pytest.approx(0.2)


def test_perfect_forecast_scores_zero():
    y = np.array([3.0, 0.0, 5.0, 2.0])
    b = block_metrics(_rows(y, y, y, y), [0.1, 0.9])
    s = summarize(b, [0.1, 0.9])
    assert s["mase"] == 0 and s["wape"] == 0 and s["smape"] == 0 and s["wql"] == 0
    assert s["coverage"] == 1.0 and s["coverage_nominal"] == pytest.approx(0.8)


def test_wape_is_revenue_weighted():
    y = np.array([10.0, 10.0])
    rows = _rows(y, np.array([5.0, 10.0]), y, y, price=np.array([4.0, 1.0]))
    assert row_wape(rows) == pytest.approx(20.0 / 50.0)


def test_smape_zero_over_zero_is_zero():
    b = block_metrics(_rows(np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3)), [0.1, 0.9])
    assert b["smape"].iloc[0] == 0.0


def test_segments():
    assert classify(np.ones(30), DAILY) == "cold_start"
    assert classify(np.ones(200), DAILY) == "smooth"
    y = np.zeros(200)
    y[::5] = 3
    assert classify(y, DAILY) == "intermittent"
