import pandas as pd
import pytest

from dff.evaluation.inventory import critical_ratio, simulate


def _rows(model, demand, q):
    return pd.DataFrame({"model": model, "y": demand, "demand": demand, "price": 10.0, "point": q,
                         "q0.5": q, "q0.75": q, "q0.9": q})


def test_critical_ratio():
    assert critical_ratio(0.05, 0.15) == pytest.approx(0.75)


def test_perfect_forecast_costs_nothing_and_errors_cost_money():
    rows = pd.concat([_rows("seasonal_naive", [5.0, 5.0], [8.0, 2.0]), _rows("oracle", [5.0, 5.0], [5.0, 5.0])],
                     ignore_index=True)
    res = simulate(rows, [0.5, 0.75, 0.9], holding_cost_rate=0.05, stockout_cost_rate=0.15).set_index(
        ["model", "policy"])
    assert res.loc[("oracle", "quantile"), "total_cost"] == 0
    # over by 3 (holding 3*0.5) + under by 3 (stockout 3*1.5)
    assert res.loc[("seasonal_naive", "quantile"), "total_cost"] == pytest.approx(1.5 + 4.5)
    assert res.loc[("oracle", "quantile"), "fill_rate"] == 1.0
    assert res.loc[("oracle", "quantile"), "vs_seasonal_naive"] == pytest.approx(-1.0)
