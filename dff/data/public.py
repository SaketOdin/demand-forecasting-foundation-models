"""Public dataset: Monash "Car Parts" (2,674 intermittent monthly series, Jan 1998 - Mar 2002).

Source: Monash Time Series Forecasting Repository on Zenodo (record 4656021, CC BY 4.0), originally
from Hyndman's ``expsmooth`` R package. It is downloaded by :func:`download` (about 40 KB, no account)
and never committed. Car-parts demand is the classic intermittent-demand benchmark, which is a
deliberately hard case for every model here, including the foundation model.

There are no prices, promotions or hierarchy in this data, so ``price`` is 1 (revenue weighting
becomes unit weighting), ``promo``/``discount``/``stockout`` are 0 and the hierarchy is flat.
"""

from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

CAR_PARTS_URL = "https://zenodo.org/records/4656021/files/car_parts_dataset_without_missing_values.zip?download=1"
TSF_NAME = "car_parts_dataset_without_missing_values.tsf"


def download(dest_dir: Path, url: str = CAR_PARTS_URL, timeout: float = 60.0) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    target = dest_dir / TSF_NAME
    if target.exists():
        return target
    with urllib.request.urlopen(url, timeout=timeout) as resp:  # noqa: S310 - fixed https URL
        payload = resp.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        member = next(n for n in zf.namelist() if n.endswith(".tsf"))
        target.write_bytes(zf.read(member))
    return target


def parse_tsf(text: str) -> pd.DataFrame:
    """Parse the Monash ``.tsf`` format (``name:start:v1,v2,...`` after ``@data``), monthly only."""
    rows: list[pd.DataFrame] = []
    in_data = False
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.lower() == "@data":
            in_data = True
            continue
        if not in_data:
            continue
        name, start, values = line.split(":", 2)
        ys = np.array([np.nan if v == "?" else float(v) for v in values.split(",")])
        start_ts = pd.Timestamp(start.split(" ")[0])
        rows.append(pd.DataFrame({"unique_id": name, "ds": pd.date_range(start_ts, periods=len(ys), freq="MS"),
                                  "y": ys}))
    return pd.concat(rows, ignore_index=True)


def load_car_parts(path: Path, n_series: int | None = None, seed: int = 7, min_nonzero: int = 10) -> pd.DataFrame:
    """Load into the panel schema; optionally a seeded sample of series with some activity."""
    df = parse_tsf(path.read_text(encoding="utf-8")).fillna(0.0)
    nz = df.groupby("unique_id")["y"].apply(lambda s: int((s > 0).sum()))
    ids = nz[nz >= min_nonzero].index.to_numpy()
    if n_series is not None and n_series < len(ids):
        ids = np.random.default_rng(seed).choice(ids, size=n_series, replace=False)
    df = df[df["unique_id"].isin(set(ids))].copy()
    df["demand"] = df["y"]
    df["price"], df["promo"], df["discount"], df["stockout"] = 1.0, 0, 0.0, 0
    df["is_holiday"], df["festival_window"] = 0, 0
    df["store"], df["category"], df["sku"] = "all", "car_parts", df["unique_id"]
    df["archetype"] = "unknown"
    return df.sort_values(["unique_id", "ds"]).reset_index(drop=True)
