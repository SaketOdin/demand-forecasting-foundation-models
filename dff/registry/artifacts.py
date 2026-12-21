"""Versioned model artifacts on a filesystem: ``<root>/<name>/v0001/{model.joblib,metadata.json}``.

A deliberately small stand-in for a model registry. Versions are immutable and monotonically
numbered; ``latest`` resolves to the highest version. Metadata records what the model was trained
on (dataset, seed, cutoff, rows), its backtest metrics and the package version, so a served
forecast can always be traced to its training run.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib


class LocalArtifactStore:
    def __init__(self, root: Path) -> None:
        self.root = root

    def versions(self, name: str) -> list[str]:
        d = self.root / name
        if not d.exists():
            return []
        return sorted(p.name for p in d.iterdir() if p.is_dir() and p.name.startswith("v"))

    def save(self, name: str, model: Any, metadata: dict[str, Any]) -> str:
        existing = self.versions(name)
        version = f"v{(int(existing[-1][1:]) + 1) if existing else 1:04d}"
        target = self.root / name / version
        target.mkdir(parents=True, exist_ok=False)
        joblib.dump(model, target / "model.joblib")
        (target / "metadata.json").write_text(json.dumps({**metadata, "name": name, "version": version},
                                                         indent=2, default=str), encoding="utf-8")
        return version

    def resolve(self, name: str, version: str = "latest") -> str:
        vs = self.versions(name)
        if not vs:
            raise FileNotFoundError(f"no artifacts for model '{name}' under {self.root}")
        if version == "latest":
            return vs[-1]
        if version not in vs:
            raise FileNotFoundError(f"model '{name}' has no version {version}; have {vs}")
        return version

    def load(self, name: str, version: str = "latest") -> tuple[Any, dict[str, Any]]:
        v = self.resolve(name, version)
        target = self.root / name / v
        meta = json.loads((target / "metadata.json").read_text(encoding="utf-8"))
        return joblib.load(target / "model.joblib"), meta
