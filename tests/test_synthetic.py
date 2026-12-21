import numpy as np

from dff.data.calendar import calendar_flags
from dff.data.synthetic import SyntheticConfig, generate


def test_seeded_and_deterministic():
    a = generate(SyntheticConfig(seed=3, n_stores=1, skus_per_category=2, n_days=200))
    b = generate(SyntheticConfig(seed=3, n_stores=1, skus_per_category=2, n_days=200))
    assert a.equals(b)
    c = generate(SyntheticConfig(seed=4, n_stores=1, skus_per_category=2, n_days=200))
    assert not a["y"].equals(c["y"])


def test_schema_and_hierarchy(tiny_panel):
    for col in ("unique_id", "ds", "y", "demand", "price", "promo", "discount", "stockout", "is_holiday",
                "festival_window", "store", "category", "sku"):
        assert col in tiny_panel.columns
    ids = tiny_panel["unique_id"].unique()
    assert all(i == f"{s}/{c}/{k}" for i, (s, c, k) in zip(
        ids, tiny_panel.drop_duplicates("unique_id")[["store", "category", "sku"]].itertuples(index=False),
        strict=True))
    assert (tiny_panel["y"] >= 0).all()


def test_stockouts_censor_sales(tiny_panel):
    so = tiny_panel[tiny_panel["stockout"] == 1]
    assert len(so) > 0
    assert (so["y"] <= so["demand"]).all()
    ok = tiny_panel[tiny_panel["stockout"] == 0]
    assert (ok["y"] == ok["demand"]).all()


def test_archetypes():
    p = generate(SyntheticConfig(seed=7, n_stores=3, skus_per_category=5))
    kinds = p.drop_duplicates("unique_id").set_index("unique_id")["archetype"]
    assert {"smooth", "intermittent", "cold_start"} <= set(kinds)
    zero_share = p.groupby("unique_id")["y"].apply(lambda s: float((s == 0).mean()))
    assert zero_share[kinds == "intermittent"].median() > 3 * zero_share[kinds == "smooth"].median()
    assert zero_share[kinds == "intermittent"].min() > 0.3
    n = p.groupby("unique_id").size()
    assert n[kinds == "cold_start"].max() < 200 < n[kinds == "smooth"].min()


def test_structural_break_lowers_one_store():
    base = SyntheticConfig(seed=5, n_stores=2, skus_per_category=2, n_days=400, intermittent_share=0,
                           cold_start_share=0)
    a = generate(base)
    b = generate(SyntheticConfig(**{**base.__dict__, "structural_break": True}))
    tail = a["ds"] > a["ds"].max() - np.timedelta64(60, "D")
    s0 = a["store"] == "S0"
    assert b.loc[tail & s0, "demand"].sum() < 0.8 * a.loc[tail & s0, "demand"].sum()
    assert b.loc[~s0, "demand"].sum() == a.loc[~s0, "demand"].sum()


def test_diwali_window_and_effect():
    import pandas as pd

    flags = calendar_flags(pd.Series(pd.to_datetime(["2025-10-20", "2025-10-12", "2025-10-01", "2025-08-15"])))
    assert flags["festival_window"].tolist() == [1, 1, 0, 0]
    assert flags["is_holiday"].tolist() == [1, 0, 0, 1]
    p = generate(SyntheticConfig(seed=7, n_stores=2, skus_per_category=3, intermittent_share=0, cold_start_share=0))
    elec = p[p["category"] == "electronics"]
    assert elec.loc[elec["festival_window"] == 1, "demand"].mean() > 1.5 * elec.loc[
        elec["festival_window"] == 0, "demand"].mean()
