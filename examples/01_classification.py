"""Пример 1: бинарная классификация — от таблицы до предсказаний.

Запуск:
    python examples/01_classification.py

Показывает полный цикл:
    1) данные и цель;
    2) train/test;
    3) Pipeline: пропуски + one-hot + RandomForest;
    4) кросс-валидация и метрики;
    5) сохранение модели и инференс.
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

RANDOM_STATE = 42


def make_data(n: int = 600) -> pd.DataFrame:
    """Синтетика вместо реального CSV: 5 признаков и цель 0/1."""
    rng = np.random.default_rng(RANDOM_STATE)
    age = np.clip(rng.normal(40, 12, n), 18, 75)
    income = rng.lognormal(10.2, 0.45, n)
    city = rng.choice(["Москва", "Казань", "Сочи"], n)
    visits = rng.poisson(3, n)
    logit = (
        -3.5
        + 0.06 * (age - 40)
        + 0.45 * np.log(income)
        + 0.25 * visits
        + np.where(city == "Москва", 1.0, 0.0)
    )
    target = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    frame = pd.DataFrame(
        {
            "age": age,
            "income": income,
            "city": city,
            "visits": visits,
            "clicked": target,
        }
    )
    frame.loc[rng.random(n) < 0.05, "age"] = np.nan
    return frame


def main() -> None:
    # 1. Данные. На экзамене: df = pd.read_csv("data/raw/my.csv")
    df = make_data()
    print("1) Размер данных:", df.shape)
    print(df.head(3).to_string(index=False))
    print("\nПропуски:\n", df.isna().sum().to_string())

    # 2. X — признаки, y — цель.
    target = "clicked"
    X = df.drop(columns=[target])
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,  # сохранить пропорцию классов
    )

    # 3. Разделяем колонки по типу.
    numeric = X.select_dtypes("number").columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]
    print("\nЧисловые:", numeric)
    print("Категориальные:", categorical)

    # 4. Препроцессинг: пропуски + one-hot.
    preprocessor = ColumnTransformer(
        [
            ("num", SimpleImputer(strategy="median"), numeric),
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
    model = Pipeline(
        [
            ("prep", preprocessor),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=200,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )

    # 5. Кросс-валидация только на train.
    cv = StratifiedKFold(
        n_splits=5, shuffle=True, random_state=RANDOM_STATE
    )
    scores = cross_val_score(
        model, X_train, y_train, cv=cv, scoring="roc_auc"
    )
    print(f"\nCV ROC AUC: {scores.mean():.3f} +- {scores.std():.3f}")

    # 6. Финальное обучение и оценка на test.
    model.fit(X_train, y_train)
    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    print(f"Test ROC AUC: {roc_auc_score(y_test, proba):.3f}")
    print("\nОтчёт по классам:")
    print(classification_report(y_test, pred))

    # 7. Сохраняем и загружаем модель.
    path = Path("artifacts/example_classification.joblib")
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    loaded = joblib.load(path)
    print(f"Модель сохранена: {path}")

    # 8. Инференс на новых строках.
    new_rows = X.iloc[:3]
    print("\nПредсказания:", loaded.predict(new_rows))
    print(
        "Вероятности:",
        loaded.predict_proba(new_rows)[:, 1].round(3),
    )


if __name__ == "__main__":
    main()
