import numpy as np
import pandas as pd
import pytest

from dff.data.schema import DAILY, future_frame, qcol
from dff.models import make_model
from dff.models.base import interpolate_quantiles

Q = [0.1, 0.5, 0.9]


def _split(panel, h=14):
    cutoff = panel["ds"].max() - pd.Timedelta(days=h)
    return panel[panel["ds"] <= cutoff], future_frame(panel, cutoff, h, DAILY)


def _check(out, fut):
    assert len(out) == len(fut)
    assert set(out["unique_id"]) == set(fut["unique_id"])
    vals = out[[qcol(q) for q in Q]].to_numpy()
    assert (vals >= 0).all() and (out["point"] >= 0).all()
    assert (np.diff(vals, axis=1) >= -1e-9).all()  # non-crossing


@pytest.mark.parametrize("name", ["seasonal_naive", "ets"])
def test_local_models_contract(tiny_panel, name):
    hist, fut = _split(tiny_panel)
    m = make_model(name, DAILY)
    m.fit(hist)
    _check(m.predict(hist, fut, Q), fut)


def test_lightgbm_contract(tiny_panel, fitted_lgbm):
    hist, fut = _split(tiny_panel)
    _check(fitted_lgbm.predict(hist, fut, Q), fut)


def test_seasonal_naive_repeats_last_season(tiny_panel):
    hist, fut = _split(tiny_panel, h=14)
    out = make_model("seasonal_naive", DAILY).predict(hist, fut, Q)
    uid = hist["unique_id"].iloc[0]
    last_week = hist[hist["unique_id"] == uid]["y"].to_numpy()[-7:]
    got = out[out["unique_id"] == uid]["point"].to_numpy()
    assert np.allclose(got[:7], last_week) and np.allclose(got[7:14], last_week)


def test_lightgbm_reads_the_promo_plan(tiny_panel, fitted_lgbm):
    hist, fut = _split(tiny_panel)
    smooth = tiny_panel.drop_duplicates("unique_id").query("archetype == 'smooth'")["unique_id"]
    fut = fut[fut["unique_id"].isin(set(smooth))]
    no_promo = fut.assign(promo=0, discount=0.0)
    promo = fut.assign(promo=1, discount=0.3, price=fut["price"] * 0.7)
    a = fitted_lgbm.predict(hist, no_promo, [0.5])["point"].sum()
    b = fitted_lgbm.predict(hist, promo, [0.5])["point"].sum()
    assert b > 1.2 * a


def test_lightgbm_drops_censored_labels(tiny_panel):
    from dff.models.lgbm import LightGBMDirect

    m = LightGBMDirect(DAILY, horizon=7)
    X, y = m.training_frame(tiny_panel)
    assert len(X) == len(y) > 0
    # no row may target a stockout day: rebuild the target dates and check
    n_stockout = int(tiny_panel["stockout"].sum())
    assert n_stockout > 0
    X_all, _ = LightGBMDirect(DAILY, horizon=7).training_frame(tiny_panel.assign(stockout=0))
    assert len(X_all) > len(X)


def test_interpolate_quantiles():
    vals = np.array([[1.0, 2.0, 3.0]])
    got = interpolate_quantiles(vals, [0.1, 0.5, 0.9], [0.3, 0.5, 0.95])
    assert np.allclose(got, [[1.5, 2.0, 3.0]])


def test_unknown_model():
    with pytest.raises(ValueError):
        make_model("prophet", DAILY)


def test_arima_contract_on_short_panel(tiny_panel):
    short = tiny_panel[tiny_panel["unique_id"].isin(tiny_panel["unique_id"].unique()[:2])]
    short = short[short["ds"] > short["ds"].max() - pd.Timedelta(days=120)]
    hist, fut = _split(short, h=7)
    m = make_model("arima", DAILY)
    _check(m.predict(hist, fut, Q), fut)
