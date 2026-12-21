"""Global LightGBM model, *direct* multi-horizon strategy with the horizon as a feature.

One model is trained across all series (a global model: intermittent and cold-start SKUs borrow
strength from the rest). Each training row is an (origin ``o``, step ``h``) pair:

* features are computed from the series **up to the origin only** -- rolling means/std, zero share,
  last value, the value one season before the target, the year-ago value, history length, recent
  promo intensity -- plus the step ``h`` itself;
* the target date contributes **known-future** covariates only: planned price (as a ratio to the
  recent average), promo flag and discount, holiday and Diwali-window flags, calendar position;
* the label is ``log1p(y[o+h])``. Days when the shelf was empty (``stockout = 1``) are dropped from
  the labels, because censored sales would teach the model to under-forecast.

Why direct rather than recursive: no error accumulation over the horizon, every step can use the
promo/price plan at its own date, quantiles come out directly (recursive quantile forecasts would
need sampling), and one model covers all steps. The cost is ``H`` rows per origin, controlled by
sampling origins every ``origin_stride`` steps.

Probabilistic output: one LightGBM quantile-regression model per training level. Quantiles are
equivariant under monotone transforms, so a quantile of ``log1p(y)`` maps back exactly with
``expm1``. Other requested levels are interpolated; the point forecast is the median.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from dff.data.calendar import days_to_next_diwali
from dff.data.schema import DS, ID, FreqSpec, Y, qcol
from dff.models.base import finalize, interpolate_quantiles, steps_between

TARGET_COVARIATES = ("promo", "discount", "is_holiday", "festival_window")


def _rolling(c: np.ndarray, o: np.ndarray, w: int) -> np.ndarray:
    """Mean over (o-w, o] from a prefix-sum array ``c`` (len n+1), using what is available."""
    lo = np.maximum(o + 1 - w, 0)
    return (c[o + 1] - c[lo]) / (o + 1 - lo)


class LightGBMDirect:
    def __init__(self, spec: FreqSpec, train_quantiles: Sequence[float] = (0.1, 0.25, 0.5, 0.75, 0.9),
                 horizon: int | None = None, n_estimators: int = 300, learning_rate: float = 0.05,
                 num_leaves: int = 31, origin_stride: int | None = None, seed: int = 7, n_jobs: int = 4) -> None:
        self.spec = spec
        self.name = "lightgbm"
        self.train_quantiles = tuple(sorted(train_quantiles))
        self.horizon = horizon or spec.horizon
        self.n_estimators = n_estimators
        self.params: dict[str, Any] = dict(learning_rate=learning_rate, num_leaves=num_leaves,
                                           min_data_in_leaf=20, bagging_fraction=0.8, bagging_freq=1,
                                           feature_fraction=0.8, seed=seed, num_threads=n_jobs, verbose=-1)
        self.origin_stride = origin_stride or (7 if spec.freq == "D" else 1)
        self.models: dict[float, Any] = {}
        self.categories: dict[str, int] = {}
        self.feature_names: list[str] = []
        self.n_train_rows = 0

    # ------------------------------------------------------------------ features
    def _features(self, y: np.ndarray, price: np.ndarray, promo_hist: np.ndarray, o: np.ndarray, h: np.ndarray,
                  target_dates: pd.DatetimeIndex, target_cov: dict[str, np.ndarray], target_price: np.ndarray,
                  category: int) -> pd.DataFrame:
        m = self.spec.season_length
        w_short, w_mid, *_ = self.spec.windows
        cy = np.concatenate([[0.0], np.cumsum(y)])
        cy2 = np.concatenate([[0.0], np.cumsum(y * y)])
        cz = np.concatenate([[0.0], np.cumsum(y == 0)])
        cp = np.concatenate([[0.0], np.cumsum(price)])
        cpr = np.concatenate([[0.0], np.cumsum(promo_hist)])
        f: dict[str, Any] = {"h": h}
        for w in self.spec.windows:
            f[f"lmean_{w}"] = np.log1p(_rolling(cy, o, w))
        mean_mid = _rolling(cy, o, w_mid)
        f["lstd"] = np.log1p(np.sqrt(np.maximum(_rolling(cy2, o, w_mid) - mean_mid**2, 0.0)))
        f["zero_share"] = _rolling(cz, o, w_mid)
        f["last"] = np.log1p(y[o])
        k = np.ceil(h / m).astype(int)
        seas_vals = []
        for j in range(4):
            idx = o + h - m * (k + j)
            seas_vals.append(np.where(idx >= 0, np.log1p(y[np.clip(idx, 0, None)]), np.nan))
        f["lseasonal"] = seas_vals[0]
        f["lseasonal_mean"] = np.nanmean(np.vstack(seas_vals), axis=0)
        period = 364 if self.spec.freq == "D" else 12
        yidx = o + h - period
        f["lyear_ago"] = np.where((yidx >= 0) & (yidx <= o), np.log1p(y[np.clip(yidx, 0, None)]), np.nan)
        f["n_obs"] = np.minimum(o + 1, 400)
        f["promo_rate"] = _rolling(cpr, o, w_mid)
        ref_price = _rolling(cp, o, w_mid)
        f["price_ratio"] = np.where(ref_price > 0, target_price / np.where(ref_price > 0, ref_price, 1.0), 1.0)
        for c in TARGET_COVARIATES:
            f[c] = target_cov[c]
        if self.spec.freq == "D":
            f["dow"] = target_dates.dayofweek.values
            doy = target_dates.dayofyear.values
            f["doy_sin"], f["doy_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
            f["days_to_diwali"] = np.clip(days_to_next_diwali(pd.Series(target_dates)).to_numpy(), 0, 60)
        f["month"] = target_dates.month.values
        f["category"] = np.full(len(o), category)
        return pd.DataFrame(f)

    @staticmethod
    def _arr(g: pd.DataFrame, col: str, default: float) -> np.ndarray:
        return g[col].to_numpy(dtype=float) if col in g.columns else np.full(len(g), default)

    def _cat(self, g: pd.DataFrame) -> int:
        name = str(g["category"].iloc[0]) if "category" in g.columns and len(g) else "_"
        return self.categories.setdefault(name, len(self.categories))

    # ------------------------------------------------------------------ fit / predict
    def training_frame(self, history: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
        xs, ys = [], []
        H, start = self.horizon, max(self.spec.season_length, 2)
        for _, g in history.groupby(ID, sort=False):
            g = g.sort_values(DS)
            n = len(g)
            if n < start + 2:
                continue
            y = g[Y].to_numpy(dtype=float)
            stockout = self._arr(g, "stockout", 0.0)
            origins = np.arange(n - 2, start - 1, -self.origin_stride)[::-1]
            o = np.repeat(origins, H)
            h = np.tile(np.arange(1, H + 1), len(origins))
            keep = o + h < n
            o, h = o[keep], h[keep]
            t = o + h
            keep = stockout[t] == 0  # censored labels out
            o, h, t = o[keep], h[keep], t[keep]
            if len(o) == 0:
                continue
            price = self._arr(g, "price", 1.0)
            cov = {c: self._arr(g, c, 0.0)[t] for c in TARGET_COVARIATES}
            dates = pd.DatetimeIndex(g[DS].to_numpy()[t])
            xs.append(self._features(y, price, self._arr(g, "promo", 0.0), o, h, dates, cov, price[t], self._cat(g)))
            ys.append(np.log1p(y[t]))
        return pd.concat(xs, ignore_index=True), np.concatenate(ys)

    def fit(self, history: pd.DataFrame) -> None:
        import lightgbm as lgb

        X, y = self.training_frame(history)
        self.feature_names = list(X.columns)
        self.n_train_rows = len(X)
        self.models = {}
        data = lgb.Dataset(X, y, free_raw_data=False)
        for q in self.train_quantiles:
            params = {**self.params, "objective": "quantile", "alpha": q}
            self.models[q] = lgb.train(params, data, num_boost_round=self.n_estimators)

    def predict(self, history: pd.DataFrame, future: pd.DataFrame, quantiles: Sequence[float]) -> pd.DataFrame:
        if not self.models:
            raise RuntimeError("LightGBMDirect.predict called before fit")
        hist = {uid: g.sort_values(DS) for uid, g in history.groupby(ID, sort=False)}
        frames, keys = [], []
        for uid, fut in future.groupby(ID, sort=False):
            fut = fut.sort_values(DS)
            g = hist.get(uid)
            if g is None or len(g) == 0:
                continue
            y = g[Y].to_numpy(dtype=float)
            o = np.full(len(fut), len(y) - 1)
            h = np.maximum(steps_between(pd.Series([g[DS].iloc[-1]] * len(fut)), fut[DS].reset_index(drop=True),
                                         self.spec), 1)
            cov = {c: self._arr(fut, c, 0.0) for c in TARGET_COVARIATES}
            price = self._arr(g, "price", 1.0)
            tprice = self._arr(fut, "price", float(price[-1]))
            frames.append(self._features(y, price, self._arr(g, "promo", 0.0), o, h, pd.DatetimeIndex(fut[DS]),
                                         cov, tprice, self._cat(g)))
            keys.append(fut[[ID, DS]])
        if not frames:
            return finalize(pd.DataFrame({ID: [], DS: [], "point": []}).assign(
                **{qcol(q): [] for q in quantiles}), quantiles)
        X = pd.concat(frames, ignore_index=True)[self.feature_names]
        key = pd.concat(keys, ignore_index=True)
        levels = list(self.train_quantiles)
        raw = np.column_stack([np.expm1(self.models[q].predict(X)) for q in levels])
        out = key.copy()
        out["point"] = interpolate_quantiles(raw, levels, [0.5])[:, 0]
        if quantiles:
            qv = interpolate_quantiles(raw, levels, list(quantiles))
            for j, q in enumerate(quantiles):
                out[qcol(q)] = qv[:, j]
        return finalize(out, quantiles)

    def feature_importance(self) -> dict[str, float]:
        model = self.models.get(0.5) or next(iter(self.models.values()))
        imp = model.feature_importance(importance_type="gain")
        total = float(imp.sum()) or 1.0
        return {n: float(v) / total for n, v in sorted(zip(self.feature_names, imp, strict=True),
                                                         key=lambda kv: -kv[1])}
