from __future__ import annotations

import pandas as pd
import pytest

from dff.data.synthetic import SyntheticConfig, generate


@pytest.fixture(scope="session")
def tiny_panel() -> pd.DataFrame:
    """6 SKUs x 400 days, fixed seed: fast enough for every test that fits a model."""
    return generate(SyntheticConfig(seed=11, n_stores=1, skus_per_category=2, n_days=400,
                                    intermittent_share=0.2, cold_start_share=0.0))


@pytest.fixture(scope="session")
def fitted_lgbm(tiny_panel):
    from dff.data.schema import DAILY
    from dff.models.lgbm import LightGBMDirect

    m = LightGBMDirect(DAILY, horizon=28, n_estimators=60, n_jobs=2)
    m.fit(tiny_panel)
    return m
