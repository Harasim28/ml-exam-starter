"""Смоук-тесты пайплайна на синтетических данных."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from mlstarter import eda, predict, train  # pyright: ignore[reportMissingImports]
from mlstarter.config import Config  # pyright: ignore[reportMissingImports]
from mlstarter.data import (  # pyright: ignore[reportMissingImports]
    TITANIC_COLUMNS,
    make_synthetic,
)
from mlstarter.features import (  # pyright: ignore[reportMissingImports]
    add_features,
    build_pipeline,
    feature_columns,
)


def _config(tmp_path: Path) -> Config:
    return Config(
        root=tmp_path,
        raw_path=tmp_path / "data" / "raw.csv",
        source="csv",
        url=None,
        target="Survived",
        id_column="PassengerId",
        test_size=0.25,
        random_state=0,
        cv_folds=3,
        n_estimators=60,
        min_samples_leaf=3,
        artifacts_dir=tmp_path / "artifacts",
        reports_dir=tmp_path / "reports",
        figures_dir=tmp_path / "reports" / "figures",
    )


def test_synthetic_schema() -> None:
    frame = make_synthetic(150, seed=0)
    assert list(frame.columns) == TITANIC_COLUMNS
    assert set(frame["Survived"].unique()) <= {0, 1}
    assert 0 < frame["Survived"].mean() < 1
    assert bool(np.asarray(frame["Age"].isna()).any())


def test_pipeline_learns_signal() -> None:
    frame = add_features(make_synthetic(600, seed=3))
    numeric, categorical = feature_columns(
        frame, "Survived", "PassengerId"
    )
    features = frame.drop(columns=["Survived", "PassengerId"])
    target = frame["Survived"]
    train_x, test_x, train_y, test_y = train_test_split(
        features,
        target,
        test_size=0.25,
        random_state=0,
        stratify=target,
    )
    pipeline = build_pipeline(
        numeric,
        categorical,
        n_estimators=60,
        random_state=0,
    )
    pipeline.fit(train_x, train_y)
    accuracy = float((pipeline.predict(test_x) == test_y).mean())
    assert accuracy > 0.65
    assert pipeline.predict_proba(test_x).shape == (len(test_x), 2)


def test_eda_report(tmp_path: Path) -> None:
    cfg = _config(tmp_path)
    cfg.raw_path.parent.mkdir(parents=True)
    make_synthetic(160, seed=1).to_csv(cfg.raw_path, index=False)

    report = eda.run(cfg)

    assert report.exists()
    text = report.read_text(encoding="utf-8")
    assert "EDA-отчёт" in text
    assert "Типы колонок" in text
    assert len(list(cfg.figures_dir.glob("*.png"))) >= 4


def test_train_and_predict(tmp_path: Path) -> None:
    cfg = _config(tmp_path)
    cfg.raw_path.parent.mkdir(parents=True)
    frame = make_synthetic(400, seed=2)
    frame.to_csv(cfg.raw_path, index=False)

    metrics = train.run(cfg)

    assert cfg.model_path.exists()
    assert cfg.metrics_path.exists()
    assert 0 <= metrics["test"]["roc_auc"] <= 1
    assert metrics["test"]["roc_auc"] > 0.6
    saved = json.loads(cfg.metrics_path.read_text(encoding="utf-8"))
    assert saved["data"]["rows"] == 400

    input_path = tmp_path / "input.csv"
    frame.drop(columns=["Survived"]).head(25).to_csv(
        input_path, index=False
    )
    output_path = tmp_path / "predictions.csv"
    predict.run(cfg, input_path, output_path)

    result = pd.read_csv(output_path)
    assert len(result) == 25
    assert {"prediction", "probability"} <= set(result.columns)
    assert result["probability"].between(0, 1).all()
