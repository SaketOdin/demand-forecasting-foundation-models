"""Ports (interfaces) of the hexagon. Adapters live in ``dff.models``, ``dff.registry``, ``dff.llm``.

The core -- backtesting, metrics, reconciliation, inventory simulation, serving -- depends only on
these protocols, so a model, an artifact store or an LLM can be swapped without touching it.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

import pandas as pd


@runtime_checkable
class Forecaster(Protocol):
    """A forecasting model.

    ``fit`` sees history only (``ds <= cutoff``). ``predict`` gets the same history (for features
    at the forecast origin) plus the future frame, which holds known-future covariates and no
    target. It returns one row per (``unique_id``, ``ds``) with ``point`` and one ``q<level>``
    column per requested quantile, all non-negative.
    """

    name: str

    def fit(self, history: pd.DataFrame) -> None: ...

    def predict(self, history: pd.DataFrame, future: pd.DataFrame, quantiles: Sequence[float]) -> pd.DataFrame: ...


class ArtifactStore(Protocol):
    """Versioned model artifacts (a lightweight registry)."""

    def save(self, name: str, model: Any, metadata: dict[str, Any]) -> str: ...

    def load(self, name: str, version: str = "latest") -> tuple[Any, dict[str, Any]]: ...

    def versions(self, name: str) -> list[str]: ...


class NarrativeWriter(Protocol):
    """Turns extracted forecast drivers into a short plain-English note for planners."""

    def write(self, drivers: dict[str, Any]) -> Any: ...
