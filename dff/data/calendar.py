"""Retail calendar for India: national holidays and festivals with moving dates.

Diwali and Holi follow the lunar calendar, so their Gregorian dates are listed per year
(2022-2027). Diwali drives a pre-festival shopping ramp (gifts, sweets, electronics), which the
synthetic generator models as ``festival_window`` -- the days leading up to the festival.
"""

from __future__ import annotations

import pandas as pd

DIWALI = ["2022-10-24", "2023-11-12", "2024-11-01", "2025-10-20", "2026-11-08", "2027-10-29"]
HOLI = ["2022-03-18", "2023-03-08", "2024-03-25", "2025-03-14", "2026-03-04", "2027-03-22"]
FIXED = ["01-01", "01-26", "08-15", "10-02", "12-25"]  # New Year, Republic Day, Independence Day, Gandhi Jayanti, Xmas

FESTIVAL_RAMP_DAYS = 10


def holiday_dates(years: range) -> pd.DatetimeIndex:
    days = [pd.Timestamp(d) for d in DIWALI + HOLI]
    days += [pd.Timestamp(f"{y}-{md}") for y in years for md in FIXED]
    return pd.DatetimeIndex(sorted(set(days)))


def diwali_dates() -> pd.DatetimeIndex:
    return pd.DatetimeIndex(pd.to_datetime(DIWALI))


def days_to_next_diwali(ds: pd.Series) -> pd.Series:
    """Days until the next Diwali (0 on the day); large when far away."""
    d = diwali_dates().values
    vals = ds.values
    idx = d.searchsorted(vals)
    out = []
    for v, i in zip(vals, idx, strict=True):
        out.append(int((d[i] - v) / pd.Timedelta(days=1)) if i < len(d) else 999)
    return pd.Series(out, index=ds.index)


def calendar_flags(ds: pd.Series) -> pd.DataFrame:
    """``is_holiday`` and ``festival_window`` (1 in the ramp before Diwali, incl. the day itself)."""
    ds = pd.to_datetime(ds)
    years = range(int(ds.dt.year.min()) - 1, int(ds.dt.year.max()) + 2)
    hol = holiday_dates(years)
    to_diwali = days_to_next_diwali(ds)
    return pd.DataFrame({
        "is_holiday": ds.isin(hol).astype(int).values,
        "festival_window": ((to_diwali >= 0) & (to_diwali <= FESTIVAL_RAMP_DAYS)).astype(int).values,
    }, index=ds.index)
