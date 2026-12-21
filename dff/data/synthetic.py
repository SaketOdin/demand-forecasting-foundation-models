"""Seeded synthetic retail panel: store x category x SKU, daily.

Everything here is simulated. Demand for each SKU is built multiplicatively from

* a base level and a linear trend;
* weekly seasonality (category-specific day-of-week profile) and yearly seasonality;
* calendar effects: national holidays and Holi, plus a ten-day Diwali shopping ramp whose size
  depends on the category (electronics and gifting spike most);
* promotions (3-7 day windows with a 10-35 % discount, own-price elasticity, a post-promo dip);
* permanent list-price changes (with the same elasticity);
* an optional structural break (one store loses a share of demand when a competitor opens).

Daily demand is then drawn from a negative binomial around that mean. Three SKU archetypes:
``smooth`` (most), ``intermittent`` (low rate, many zero days) and ``cold_start`` (launched late,
little history at the forecast origins). Stockouts censor observed sales: on a stockout day
``y < demand`` and ``stockout = 1``. The latent ``demand`` column is kept for the inventory simulation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from dff.data.calendar import calendar_flags

CATEGORIES = {
    # name: (base level range, festival uplift, weekend uplift, list price range in INR)
    "grocery": ((20.0, 60.0), 0.45, 0.25, (40.0, 250.0)),
    "personal_care": ((8.0, 25.0), 0.30, 0.15, (90.0, 600.0)),
    "electronics": ((2.0, 8.0), 1.20, 0.35, (900.0, 15000.0)),
}


@dataclass(frozen=True)
class SyntheticConfig:
    seed: int = 7
    n_stores: int = 3
    skus_per_category: int = 5
    n_days: int = 730
    start: str = "2024-01-01"
    intermittent_share: float = 0.2
    cold_start_share: float = 0.15
    structural_break: bool = False
    break_days_before_end: int = 60
    break_store: int = 0
    break_multiplier: float = 0.65


def _promo_calendar(rng: np.random.Generator, n: int) -> tuple[np.ndarray, np.ndarray]:
    promo = np.zeros(n, dtype=int)
    discount = np.zeros(n)
    t = int(rng.integers(5, 40))
    while t < n:
        length = int(rng.integers(3, 8))
        d = float(rng.uniform(0.10, 0.35))
        promo[t:t + length] = 1
        discount[t:t + length] = d
        t += length + int(rng.integers(25, 70))
    return promo, discount


def _sku_series(rng: np.random.Generator, cfg: SyntheticConfig, dates: pd.DatetimeIndex, flags: pd.DataFrame,
                category: str, archetype: str, store: int) -> dict[str, np.ndarray]:
    n = len(dates)
    (lo, hi), fest_up, weekend_up, (p_lo, p_hi) = CATEGORIES[category]
    t = np.arange(n)

    level = rng.uniform(0.1, 0.5) if archetype == "intermittent" else rng.uniform(lo, hi) * rng.uniform(0.7, 1.3)
    trend = 1.0 + rng.uniform(-0.15, 0.25) * t / 365.0

    dow = dates.dayofweek.values
    weekly = np.where(dow >= 5, 1.0 + weekend_up, 1.0) * (1.0 + 0.05 * np.sin(2 * np.pi * dow / 7))
    doy = dates.dayofyear.values
    phase = rng.uniform(0, 2 * np.pi)
    yearly = 1.0 + rng.uniform(0.05, 0.2) * np.sin(2 * np.pi * doy / 365.25 + phase)

    fw = flags["festival_window"].values
    hol = flags["is_holiday"].values
    calendar = (1.0 + fest_up * fw * rng.uniform(0.7, 1.3)) * (1.0 + 0.3 * hol)

    list_price = np.full(n, rng.uniform(p_lo, p_hi))
    for _ in range(int(rng.integers(0, 3))):  # permanent price changes
        at = int(rng.integers(60, n - 30))
        list_price[at:] *= 1.0 + rng.uniform(-0.15, 0.15)
    promo, discount = _promo_calendar(rng, n)
    price = list_price * (1.0 - discount)
    elasticity = rng.uniform(1.5, 3.0)
    ref = list_price[0]
    price_effect = (price / ref) ** (-elasticity)
    post_dip = np.ones(n)
    ends = np.where((promo[:-1] == 1) & (promo[1:] == 0))[0] + 1
    for e in ends:
        post_dip[e:e + 3] = 0.8  # pull-forward: demand dips after a promo

    brk = np.ones(n)
    if cfg.structural_break and store == cfg.break_store:
        brk[n - cfg.break_days_before_end:] = cfg.break_multiplier

    mu = level * trend * weekly * yearly * calendar * price_effect * post_dip * brk

    if archetype == "intermittent":
        occurs = rng.random(n) < np.clip(mu, 0, 0.95)
        size = 1 + rng.poisson(rng.uniform(0.3, 2.0), n)
        demand = (occurs * size).astype(float)
    else:
        r = 8.0  # NB dispersion: var = mu + mu^2 / r
        demand = rng.negative_binomial(r, r / (r + mu)).astype(float)

    alive = np.ones(n, dtype=bool)
    if archetype == "cold_start":
        launch = n - int(rng.integers(100, 160))
        alive[:launch] = False
        ramp = np.clip((t - launch) / 21.0, 0.2, 1.0)  # launch ramp-up over three weeks
        demand = np.floor(demand * ramp)

    stockout = np.zeros(n, dtype=int)
    if archetype != "intermittent":
        s = 0
        while s < n:
            s += int(rng.geometric(1 / 90))  # roughly one stockout episode a quarter
            if s >= n:
                break
            length = int(rng.integers(1, 5))
            stockout[s:s + length] = 1
            s += length
    sales = np.where(stockout == 1, np.floor(demand * rng.uniform(0.0, 0.5, n)), demand)

    return {"alive": alive, "y": sales, "demand": demand, "price": np.round(price, 2),
            "promo": promo, "discount": np.round(discount, 3), "stockout": stockout}


def generate(cfg: SyntheticConfig | None = None) -> pd.DataFrame:
    cfg = cfg or SyntheticConfig()
    rng = np.random.default_rng(cfg.seed)
    dates = pd.date_range(cfg.start, periods=cfg.n_days, freq="D")
    flags = calendar_flags(pd.Series(dates)).reset_index(drop=True)

    frames = []
    for store in range(cfg.n_stores):
        for category in CATEGORIES:
            for k in range(cfg.skus_per_category):
                u = rng.random()
                archetype = ("intermittent" if u < cfg.intermittent_share
                             else "cold_start" if u < cfg.intermittent_share + cfg.cold_start_share
                             else "smooth")
                # each SKU draws from its own child stream, so toggling the structural break (or any
                # other per-SKU option) leaves every other SKU's history bit-for-bit unchanged
                sku_rng = np.random.default_rng(int(rng.integers(2**63 - 1)))
                cols = _sku_series(sku_rng, cfg, dates, flags, category, archetype, store)
                alive = cols.pop("alive")
                df = pd.DataFrame({"ds": dates, **cols, **{c: flags[c].values for c in flags.columns}})
                df = df[alive]
                df.insert(0, "unique_id", f"S{store}/{category}/SKU{k:02d}")
                df["store"], df["category"], df["sku"] = f"S{store}", category, f"SKU{k:02d}"
                df["archetype"] = archetype
                frames.append(df)
    panel = pd.concat(frames, ignore_index=True)
    for c in ("promo", "stockout", "is_holiday", "festival_window"):
        panel[c] = panel[c].astype(int)
    return panel.sort_values(["unique_id", "ds"]).reset_index(drop=True)
