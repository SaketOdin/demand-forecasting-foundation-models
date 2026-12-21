import numpy as np
import pandas as pd

from dff.data.schema import DAILY
from dff.evaluation.backtest import BacktestConfig, cutoffs
from dff.evaluation.reconcile import aggregate, evaluate, level_of, reconcile
from dff.models import make_model


def test_summing_matrix(tiny_panel):
    nodes, S = aggregate(tiny_panel)
    n_bottom = tiny_panel["unique_id"].nunique()
    assert S.shape[1] == n_bottom
    assert S.loc["total"].sum() == n_bottom
    assert level_of("total") == "total" and level_of("S0") == "store" and level_of("S0/grocery") == \
        "store/category" and level_of("S0/grocery/SKU00") == "sku"
    tot = nodes[nodes["unique_id"] == "total"].set_index("ds")["y"]
    assert tot.sum() == tiny_panel["y"].sum()


def _base(S):
    rng = np.random.default_rng(0)
    return pd.DataFrame(rng.uniform(1, 10, size=(len(S.index), 5)), index=S.index)


def test_reconciled_forecasts_are_coherent(tiny_panel):
    _, S = aggregate(tiny_panel)
    base = _base(S)
    for method in ("bottom_up", "mint_wls"):
        rec = reconcile(base, S, method)
        bottom = rec.loc[S.columns].to_numpy()
        assert np.allclose(S.to_numpy() @ bottom, rec.to_numpy())
    bu = reconcile(base, S, "bottom_up")
    assert np.allclose(bu.loc[S.columns], base.loc[S.columns])


def test_evaluate_reports_every_level(tiny_panel):
    cfg = BacktestConfig(horizon=14, n_origins=1)
    table = evaluate(tiny_panel, make_model("seasonal_naive", DAILY), cutoffs(tiny_panel, cfg, DAILY), 14, DAILY)
    assert list(table.index) == ["total", "store", "store/category", "sku"]
    assert set(table.columns) == {"base", "bottom_up", "mint_wls"}
    assert table.loc["sku", "base"] == table.loc["sku", "bottom_up"]
