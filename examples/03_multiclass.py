"""Пример 3: мультикласс — выбор одного из нескольких классов.

Запуск:
    python examples/03_multiclass.py

Используется встроенный iris, поэтому интернет не нужен.
Классы здесь строковые: setosa / versicolor / virginica.
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42


def main() -> None:
    # 1. Встроенный датасет: 150 строк, 4 числовых признака, 3 класса.
    iris = load_iris(as_frame=True)
    df = iris.frame.rename(columns={"target": "species"})
    names = {0: "setosa", 1: "versicolor", 2: "virginica"}
    df["species"] = df["species"].map(names)
    print("1) Размер данных:", df.shape)
    print(df["species"].value_counts().to_string())

    target = "species"
    X = df.drop(columns=[target])
    y = df[target]
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    # 2. Все признаки числовые: масштабирование + one-hot не нужен.
    preprocessor = ColumnTransformer(
        [("num", StandardScaler(), list(X.columns))]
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

    # 3. Для мультикласса удобна macro- F1: все классы важны одинаково.
    cv = StratifiedKFold(
        n_splits=5, shuffle=True, random_state=RANDOM_STATE
    )
    scores = cross_val_score(
        model, X_train, y_train, cv=cv, scoring="f1_macro"
    )
    print(f"\nCV F1 macro: {scores.mean():.3f} +- {scores.std():.3f}")

    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    print(f"Test F1 macro: {f1_score(y_test, pred, average='macro'):.3f}")
    print("\nОтчёт по классам:")
    print(classification_report(y_test, pred))

    # 4. Вероятности по каждому классу.
    proba = model.predict_proba(X_test)
    print("Классы модели:", list(model.classes_))
    print("Матрица вероятностей (3 строки):")
    print(np.round(proba[:3], 3))

    # 5. Формат для сохранения: класс + уверенность.
    predicted = model.classes_[proba.argmax(axis=1)]
    confidence = proba.max(axis=1)
    result = pd.DataFrame(
        {"prediction": predicted, "confidence": confidence.round(4)}
    )
    result.to_csv("predictions_multiclass.csv", index=False)
    print(f"\nСохранено строк: {len(result)}")

    path = Path("artifacts/example_multiclass.joblib")
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    loaded = joblib.load(path)
    print("\nПредсказания:", loaded.predict(X.iloc[:3]))


if __name__ == "__main__":
    main()
