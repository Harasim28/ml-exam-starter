"""Загрузка YAML-конфига и разрешение путей от корня репозитория."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class Config:
    """Плоское представление config.yaml с абсолютными путями."""

    root: Path
    raw_path: Path
    source: str
    url: str | None
    target: str
    id_column: str | None
    test_size: float
    random_state: int
    cv_folds: int
    n_estimators: int
    min_samples_leaf: int
    artifacts_dir: Path
    reports_dir: Path
    figures_dir: Path

    @property
    def model_path(self) -> Path:
        return self.artifacts_dir / "model.joblib"

    @property
    def metrics_path(self) -> Path:
        return self.artifacts_dir / "metrics.json"


def _resolve(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def load_config(path: str | Path = "configs/config.yaml") -> Config:
    """Читает YAML; относительные пути считаются от корня проекта."""
    path = Path(path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"config not found: {path}")
    root = path.parent.parent
    raw: dict[str, Any] = yaml.safe_load(path.read_text("utf-8")) or {}

    data = raw.get("data", {})
    split = raw.get("split", {})
    cv = raw.get("cv", {})
    model = raw.get("model", {})
    out = raw.get("outputs", {})

    return Config(
        root=root,
        raw_path=_resolve(root, data.get("path", "data/raw/titanic.csv")),
        source=data.get("source", "titanic"),
        url=data.get("url") or None,
        target=data.get("target", "Survived"),
        id_column=data.get("id_column") or None,
        test_size=float(split.get("test_size", 0.2)),
        random_state=int(split.get("random_state", 42)),
        cv_folds=int(cv.get("folds", 5)),
        n_estimators=int(model.get("n_estimators", 300)),
        min_samples_leaf=int(model.get("min_samples_leaf", 3)),
        artifacts_dir=_resolve(root, out.get("artifacts", "artifacts")),
        reports_dir=_resolve(root, out.get("reports", "reports")),
        figures_dir=_resolve(root, out.get("figures", "reports/figures")),
    )
