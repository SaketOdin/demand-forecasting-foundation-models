"""Zero-shot foundation model: Amazon Chronos-Bolt (tiny/small) from Hugging Face, on CPU.

Nothing is trained: ``fit`` is a no-op and the pretrained network reads each series' raw history
(the last ``context_length`` values) and emits its native quantile grid (0.1 ... 0.9), which is
interpolated to the requested levels. Chronos-Bolt is univariate: it sees **no** price, promo or
calendar covariates. That is the honest comparison point -- and the reason it tends to lose on
promo-driven SKUs, where LightGBM reads the promo plan.

Requires the ``[fm]`` extra (``chronos-forecasting`` + ``torch``). Weights are downloaded once to
the Hugging Face cache (~35 MB for tiny); CI caches that directory between runs.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, ClassVar

import numpy as np
import pandas as pd

from dff.data.schema import DS, ID, Y, qcol
from dff.models.base import finalize, interpolate_quantiles


class ChronosBolt:
    _pipelines: ClassVar[dict[tuple[str, str], Any]] = {}  # loaded once per process

    def __init__(self, model_id: str = "amazon/chronos-bolt-tiny", device: str = "cpu", context_length: int = 512,
                 batch_size: int = 64) -> None:
        self.model_id = model_id
        self.device = device
        self.context_length = context_length
        self.batch_size = batch_size
        self.name = "chronos_bolt"

    def _pipeline(self) -> Any:
        key = (self.model_id, self.device)
        if key not in self._pipelines:
            import torch
            from chronos import BaseChronosPipeline

            torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
            self._pipelines[key] = BaseChronosPipeline.from_pretrained(
                self.model_id, device_map=self.device, dtype=torch.float32)
        return self._pipelines[key]

    def fit(self, history: pd.DataFrame) -> None:  # zero-shot
        return None

    def predict(self, history: pd.DataFrame, future: pd.DataFrame, quantiles: Sequence[float]) -> pd.DataFrame:
        import torch

        pipe = self._pipeline()
        native = [float(q) for q in pipe.quantiles]
        hist = {uid: g.sort_values(DS)[Y].to_numpy(dtype=np.float32) for uid, g in history.groupby(ID, sort=False)}
        groups = [(uid, fut.sort_values(DS)) for uid, fut in future.groupby(ID, sort=False) if uid in hist]
        if not groups:
            return finalize(pd.DataFrame(columns=[ID, DS, "point", *[qcol(q) for q in quantiles]]), quantiles)
        h = max(len(f) for _, f in groups)
        out = []
        for i in range(0, len(groups), self.batch_size):
            batch = groups[i:i + self.batch_size]
            ctx = [torch.tensor(hist[uid][-self.context_length:]) for uid, _ in batch]
            with torch.no_grad():
                pred = pipe.predict(ctx, prediction_length=h).numpy()  # (batch, n_native_q, h)
            for (uid, fut), p in zip(batch, pred, strict=True):
                n = len(fut)
                grid = p[:, :n].T  # (n, n_native_q)
                row = pd.DataFrame({ID: uid, DS: fut[DS].to_numpy()})
                row["point"] = interpolate_quantiles(grid, native, [0.5])[:, 0]
                if quantiles:
                    qv = interpolate_quantiles(grid, native, list(quantiles))
                    for j, q in enumerate(quantiles):
                        row[qcol(q)] = qv[:, j]
                out.append(row)
        return finalize(pd.concat(out, ignore_index=True), quantiles)
