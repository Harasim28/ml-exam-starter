"""Обучение: кросс-валидация, финальная модель и артефакты."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import cast

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate,
    train_test_split,
)

matplotlib.use("Agg")

from .config import Config  # noqa: E402
from .data import ensure_data  # noqa: E402
from .features import (  # noqa: E402
    add_features,
    build_pipeline,
    feature_columns,
)


def load_frame(cfg: Config) -> pd.DataFrame:
    source = ensure_data(cfg)
    frame = add_features(pd.read_csv(source))
    if cfg.target not in frame.columns:
        raise ValueError(
            f"target column {cfg.target!r} not found in {source}"
        )
    return frame


def run(cfg: Config) -> dict:
    """Обучает модель, пишет model.joblib, metrics.json и графики."""
    frame = load_frame(cfg)
    numeric, categorical = feature_columns(
        frame, cfg.target, cfg.id_column
    )
    drop = [cfg.target] + ([cfg.id_column] if cfg.id_column else [])
    features = frame.drop(columns=drop)
    target = frame[cfg.target].astype(int)
    if target.nunique() != 2:
        raise ValueError("поддерживается только бинарная классификация")

    features_train, features_test, target_train, target_test = (
        train_test_split(
            features,
            target,
            test_size=cfg.test_size,
            random_state=cfg.random_state,
            stratify=target,
        )
    )
    pipeline = build_pipeline(
        numeric,
        categorical,
        n_estimators=cfg.n_estimators,
        min_samples_leaf=cfg.min_samples_leaf,
        random_state=cfg.random_state,
    )
    # CV только на train: test не трогаем до финальной оценки.
    cv = StratifiedKFold(
        n_splits=cfg.cv_folds,
        shuffle=True,
        random_state=cfg.random_state,
    )
    cv_result = cross_validate(
        pipeline,
        features_train,
        target_train,
        cv=cv,
        scoring={
            "accuracy": "accuracy",
            "f1": "f1",
            "roc_auc": "roc_auc",
        },
        n_jobs=-1,
    )
    # Финальная модель обучается на всём train.
    pipeline.fit(features_train, target_train)
    probabilities = pipeline.predict_proba(features_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    metrics = {
        "trained_at": datetime.now(timezone.utc).isoformat(
            timespec="seconds"
        ),
        "data": {
            "rows": int(len(frame)),
            "train_rows": int(len(features_train)),
            "test_rows": int(len(features_test)),
            "positive_rate": round(float(target.mean()), 4),
        },
        "cv": {
            name: {
                "mean": round(
                    float(cv_result[f"test_{name}"].mean()), 4
                ),
                "std": round(
                    float(cv_result[f"test_{name}"].std()), 4
                ),
            }
            for name in ("accuracy", "f1", "roc_auc")
        },
        "test": {
            "accuracy": round(
                float(accuracy_score(target_test, predictions)), 4
            ),
            "precision": round(
                float(
                    precision_score(
                        target_test, predictions, zero_division="warn"
                    )
                ),
                4,
            ),
            "recall": round(
                float(
                    recall_score(
                        target_test, predictions, zero_division="warn"
                    )
                ),
                4,
            ),
            "f1": round(
                float(
                    f1_score(target_test, predictions, zero_division="warn")
                ),
                4,
            ),
            "roc_auc": round(
                float(roc_auc_score(target_test, probabilities)), 4
            ),
        },
    }

    cfg.artifacts_dir.mkdir(parents=True, exist_ok=True)
    cfg.figures_dir.mkdir(parents=True, exist_ok=True)
    # Сохраняем пайплайн целиком: predict повторит препроцессинг.
    bundle = {
        "pipeline": pipeline,
        "features": list(features.columns),
        "target": cfg.target,
        "id_column": cfg.id_column,
        "trained_at": metrics["trained_at"],
        "sklearn_version": sklearn.__version__,
    }
    joblib.dump(bundle, cfg.model_path)
    cfg.metrics_path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    report = classification_report(
        target_test, predictions, digits=3, zero_division="warn"
    )
    (cfg.artifacts_dir / "classification_report.txt").write_text(
        cast(str, report), encoding="utf-8"
    )

    fig, ax = plt.subplots(figsize=(4, 3.5))
    ConfusionMatrixDisplay.from_predictions(
        target_test, predictions, ax=ax, cmap="Blues"
    )
    ax.set_title("Confusion matrix (test)")
    fig.tight_layout()
    fig.savefig(cfg.figures_dir / "confusion_matrix.png", dpi=140)
    plt.close(fig)

    # Насколько падает ROC AUC, если перемешать признак.
    perm = permutation_importance(
        pipeline,
        features_test,
        target_test,
        scoring="roc_auc",
        n_repeats=5,
        random_state=cfg.random_state,
        n_jobs=-1,
    )
    means = np.asarray(perm["importances_mean"], dtype=float)
    stds = np.asarray(perm["importances_std"], dtype=float)
    order = np.argsort(means)[-12:]
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.barh(
        [features.columns[i] for i in order],
        means[order],
        xerr=stds[order],
    )
    ax.set_xlabel("ROC AUC drop when shuffled")
    ax.set_title("Permutation importance (test)")
    fig.tight_layout()
    fig.savefig(cfg.figures_dir / "feature_importance.png", dpi=140)
    plt.close(fig)

    print(f"[train] model: {cfg.model_path}")
    print(
        "[train] test "
        f"accuracy={metrics['test']['accuracy']:.3f} "
        f"f1={metrics['test']['f1']:.3f} "
        f"roc_auc={metrics['test']['roc_auc']:.3f}"
    )
    return metrics
