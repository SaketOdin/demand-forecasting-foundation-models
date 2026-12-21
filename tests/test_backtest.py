import pandas as pd
import pytest

from dff.data.schema import DAILY, future_frame
from dff.evaluation.backtest import BacktestConfig, _check_no_leak, cutoffs, run_backtest, scored_rows
from dff.models import make_model


def _factories():
    return {"seasonal_naive": lambda: make_model("seasonal_naive", DAILY),
            "lightgbm": lambda: make_model("lightgbm", DAILY, n_estimators=40, horizon=14, n_jobs=2)}


def test_cutoffs_end_at_last_window(tiny_panel):
    cfg = BacktestConfig(horizon=14, n_origins=3)
    cuts = cutoffs(tiny_panel, cfg, DAILY)
    last = tiny_panel["ds"].max()
    assert cuts[-1] == last - pd.Timedelta(days=14)
    assert [b - a for a, b in zip(cuts, cuts[1:], strict=False)] == [pd.Timedelta(days=14)] * 2


def test_future_frame_hides_targets(tiny_panel):
    cutoff = tiny_panel["ds"].max() - pd.Timedelta(days=7)
    fut = future_frame(tiny_panel, cutoff, 7, DAILY)
    assert not {"y", "demand", "stockout"} & set(fut.columns)
    assert fut["ds"].min() > cutoff


def test_leak_guard_raises():
    hist = pd.DataFrame({"unique_id": ["a"], "ds": [pd.Timestamp("2025-01-02")], "y": [1.0]})
    fut = pd.DataFrame({"unique_id": ["a"], "ds": [pd.Timestamp("2025-01-03")], "y": [1.0]})
    with pytest.raises(AssertionError):
        _check_no_leak(hist, fut, pd.Timestamp("2025-01-02"))
    with pytest.raises(AssertionError):
        _check_no_leak(hist, fut.drop(columns="y"), pd.Timestamp("2025-01-01"))


def test_forecasts_do_not_depend_on_the_future(tiny_panel):
    """Scramble every target after the first cutoff: forecasts must not move, only the actuals."""
    cfg = BacktestConfig(horizon=14, n_origins=2, quantiles=(0.1, 0.5, 0.9))
    first = cutoffs(tiny_panel, cfg, DAILY)[0]
    a = run_backtest(tiny_panel, _factories(), cfg, DAILY)
    scrambled = tiny_panel.copy()
    after = scrambled["ds"] > first
    scrambled.loc[after, "y"] = scrambled.loc[after, "y"].sample(frac=1.0, random_state=0).to_numpy() + 5
    b = run_backtest(scrambled, _factories(), cfg, DAILY)
    fa = a.forecasts[a.forecasts["cutoff"] == first].sort_values(["model", "unique_id", "ds"])
    fb = b.forecasts[b.forecasts["cutoff"] == first].sort_values(["model", "unique_id", "ds"])
    assert fa["point"].to_numpy() == pytest.approx(fb["point"].to_numpy())
    assert not (fa["y"].to_numpy() == fb["y"].to_numpy()).all()


def test_scored_rows_drop_stockouts_and_carry_segments(tiny_panel):
    cfg = BacktestConfig(horizon=14, n_origins=1, quantiles=(0.1, 0.5, 0.9))
    res = run_backtest(tiny_panel, {"seasonal_naive": _factories()["seasonal_naive"]}, cfg, DAILY)
    rows = scored_rows(res)
    assert (rows["stockout"] == 0).all()
    assert rows["segment"].notna().all() and rows["scale"].notna().any()
