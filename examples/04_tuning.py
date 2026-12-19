"""Пример 4: сравнение моделей, подбор гиперпараметров, стекинг.

Запуск:
    python examples/04_tuning.py

Что показывает:
    1) сравнение 3-4 моделей на одном CV;
    2) GridSearchCV и RandomizedSearchCV;
    3) Optuna (если установлена);
    4) VotingClassifier и StackingClassifier;
    5) честное сравнение с одиночной моделью.

CatBoost используется только если он установлен: без интернета
поставить его нельзя, поэтому есть fallback на HistGradientBoosting.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    StackingClassifier,
    VotingClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    from catboost import CatBoostClassifier  # pyright: ignore[reportMissingImports]
except ImportError:
    CatBoostClassifier = None

RANDOM_STATE = 42


def make_data(n: int = 600) -> pd.DataFrame:
    """Синтетика: 2 числа, 2 категории, цель 0/1."""
    rng = np.random.default_rng(RANDOM_STATE)
    age = np.clip(rng.normal(40, 12, n), 18, 75)
    income = rng.lognormal(10.2, 0.45, n)
    city = rng.choice(["Москва", "Казань", "Сочи"], n)
    segment = rng.choice(["new", "regular", "vip"], n)
    logit = (
        -4.0
        + 0.05 * (age - 40)
        + 0.5 * np.log(income)
        + np.where(city == "Москва", 1.0, 0.0)
        + np.where(segment == "vip", 1.2, 0.0)
    )
    target = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    frame = pd.DataFrame(
        {
            "age": age,
            "income": income,
            "city": city,
            "segment": segment,
            "target": target,
        }
    )
    frame.loc[rng.random(n) < 0.05, "age"] = np.nan
    return frame


def main() -> None:
    df = make_data()
    target = "target"
    X = df.drop(columns=[target])
    y = df[target]
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    numeric = X.select_dtypes("number").columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]
    preprocessor = ColumnTransformer(
        [
            (
                "num",
                Pipeline(
                    [
                        (
                            "imputer",
                            SimpleImputer(strategy="median"),
                        ),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric,
            ),
            (
                "cat",
                Pipeline(
                    [
                        (
                            "imputer",
                            SimpleImputer(strategy="most_frequent"),
                        ),
                        (
                            "onehot",
                            OneHotEncoder(handle_unknown="ignore"),
                        ),
                    ]
                ),
                categorical,
            ),
        ]
    )
    cv = StratifiedKFold(
        n_splits=3, shuffle=True, random_state=RANDOM_STATE
    )

    def make_model(estimator: object) -> Pipeline:
        return Pipeline(
            [("prep", clone(preprocessor)), ("clf", estimator)]
        )

    # 1. Кандидаты. CatBoost добавляем только если он есть в окружении.
    candidates: dict[str, Pipeline] = {
        "logreg": make_model(
            LogisticRegression(
                max_iter=2000, class_weight="balanced"
            )
        ),
        "rf": make_model(
            RandomForestClassifier(
                n_estimators=200,
                class_weight="balanced",
                random_state=RANDOM_STATE,
            )
        ),
        "hist_gb": make_model(
            HistGradientBoostingClassifier(
                max_iter=200, random_state=RANDOM_STATE
            )
        ),
    }
    if CatBoostClassifier is not None:
        candidates["catboost"] = make_model(
            CatBoostClassifier(
                iterations=200, verbose=0, random_seed=RANDOM_STATE
            )
        )

    print("1) Сравнение моделей (CV ROC AUC):")
    base_scores: dict[str, float] = {}
    for name, model in candidates.items():
        scores = cross_val_score(
            model, X_train, y_train, cv=cv, scoring="roc_auc"
        )
        base_scores[name] = float(scores.mean())
        print(f"   {name:10s} {scores.mean():.3f} +- {scores.std():.3f}")

    print(
        "\n2) GridSearchCV для RandomForest:"
    )
    grid = GridSearchCV(
        make_model(
            RandomForestClassifier(
                class_weight="balanced", random_state=RANDOM_STATE
            )
        ),
        {
            "clf__n_estimators": [100, 200],
            "clf__max_depth": [None, 10],
            "clf__min_samples_leaf": [1, 3],
        },
        cv=cv,
        scoring="roc_auc",
        n_jobs=-1,
    )
    grid.fit(X_train, y_train)
    print("   best params:", grid.best_params_)
    print(f"   best CV: {grid.best_score_:.3f}")

    print("\n3) RandomizedSearchCV для HistGradientBoosting:")
    random_search = RandomizedSearchCV(
        make_model(
            HistGradientBoostingClassifier(random_state=RANDOM_STATE)
        ),
        {
            "clf__learning_rate": [0.03, 0.05, 0.1],
            "clf__max_depth": [3, 5, None],
            "clf__max_iter": [100, 200],
        },
        n_iter=6,
        cv=cv,
        scoring="roc_auc",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    random_search.fit(X_train, y_train)
    print("   best params:", random_search.best_params_)
    print(f"   best CV: {random_search.best_score_:.3f}")

    print("\n4) Optuna для RandomForest (10 trials):")
    try:
        import optuna

        optuna.logging.set_verbosity(optuna.logging.WARNING)

        def objective(trial) -> float:
            model = make_model(
                RandomForestClassifier(
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                )
            )
            model.set_params(
                clf__n_estimators=trial.suggest_int(
                    "n_estimators", 100, 400, step=100
                ),
                clf__max_depth=trial.suggest_int("max_depth", 3, 15),
                clf__min_samples_leaf=trial.suggest_int(
                    "min_samples_leaf", 1, 5
                ),
            )
            return float(
                cross_val_score(
                    model, X_train, y_train, cv=cv,
                    scoring="roc_auc",
                ).mean()
            )

        study = optuna.create_study(direction="maximize")
        study.optimize(objective, n_trials=10)
        print("   best params:", study.best_params)
        print(f"   best CV: {study.best_value:.3f}")
    except ImportError:
        print("   optuna не установлена — шаг пропущен")

    # 5. Ансамбли: soft-voting и стекинг.
    rf = grid.best_estimator_
    hgb = random_search.best_estimator_
    lr = candidates["logreg"]

    voting = VotingClassifier(
        [("rf", rf), ("hgb", hgb), ("lr", lr)], voting="soft"
    )
    stack = StackingClassifier(
        [("rf", rf), ("hgb", hgb), ("lr", lr)],
        final_estimator=LogisticRegression(max_iter=1000),
        cv=3,
        n_jobs=-1,
    )

    print("\n5) Итог на test (ROC AUC):")
    for name, model in [("rf_best", rf), ("hgb_best", hgb)]:
        model.fit(X_train, y_train)
        score = roc_auc_score(
            y_test, model.predict_proba(X_test)[:, 1]
        )
        print(f"   {name:10s} {score:.3f}")

    for name, model in [("voting", voting), ("stacking", stack)]:
        model.fit(X_train, y_train)
        score = roc_auc_score(
            y_test, model.predict_proba(X_test)[:, 1]
        )
        print(f"   {name:10s} {score:.3f}")


if __name__ == "__main__":
    main()
