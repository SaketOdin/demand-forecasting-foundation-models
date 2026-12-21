"""Foundation-model smoke test: tiny series count, run with ``pytest -m fm`` (needs the [fm] extra)."""

import pandas as pd
import pytest

from dff.data.schema import DAILY, future_frame
from dff.data.synthetic import SyntheticConfig, generate

pytestmark = pytest.mark.fm


def test_chronos_bolt_zero_shot_smoke():
    pytest.importorskip("chronos")
    from dff.models.chronos import ChronosBolt

    panel = generate(SyntheticConfig(seed=3, n_stores=1, skus_per_category=1, n_days=200))
    cutoff = panel["ds"].max() - pd.Timedelta(days=7)
    hist, fut = panel[panel["ds"] <= cutoff], future_frame(panel, cutoff, 7, DAILY)
    out = ChronosBolt().predict(hist, fut, [0.1, 0.5, 0.9])
    assert len(out) == len(fut) == 3 * 7
    assert (out["q0.1"] <= out["q0.5"]).all() and (out["q0.5"] <= out["q0.9"]).all()
    assert out["point"].gt(0).any()
