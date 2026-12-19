"""Пример 2: регрессия — предсказание числа.

Запуск:
    python examples/02_regression.py

Отличия от классификации:
    - модель RandomForestRegressor;
    - метрики MAE / RMSE / R2;
    - на выходе число, а не класс.
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

RANDOM_STATE = 42


def make_data(n: int = 600) -> pd.DataFrame:
    """Синтетика: цена квартиры от площади, комнат, района и возраста."""
    rng = np.random.default_rng(7)
    area = rng.uniform(20, 120, n)
    rooms = rng.integers(1, 5, n)
    district = rng.choice(["центр", "спальный", "пригород"], n)
    age = rng.uniform(0, 40, n)
    price = (
        30
        + 1.2 * area
        + 8 * rooms
        + 10 * (district == "центр")
        - 0.4 * age
        + rng.normal(0, 5, n)
    ) * 1000
    frame = pd.DataFrame(
        {
            "area": area,
            "rooms": rooms,
            "district": district,
            "age": age,
            "price": price,
        }
    )
    frame.loc[rng.random(n) < 0.03, "area"] = np.nan
    return frame


def main() -> None:
    df = make_data()
    print("1) Размер данных:", df.shape)

    target = "price"
    X = df.drop(columns=[target])
    y = df[target]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )

    numeric = X.select_dtypes("number").columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]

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
                "reg",
                RandomForestRegressor(
                    n_estimators=200,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )

    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    # neg_mean_absolute_error — sklearn отдаёт минус, чтобы «больше = лучше».
    scores = cross_val_score(
        model, X_train, y_train, cv=cv,
        scoring="neg_mean_absolute_error",
    )
    print(f"\nCV MAE: {-scores.mean():.0f} +- {scores.std():.0f}")

    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, pred)
    rmse = mean_squared_error(y_test, pred) ** 0.5
    r2 = r2_score(y_test, pred)
    print(f"Test MAE:  {mae:.0f}")
    print(f"Test RMSE: {rmse:.0f}")
    print(f"Test R2:   {r2:.3f}")

    path = Path("artifacts/example_regression.joblib")
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)

    loaded = joblib.load(path)
    print("\nПредсказания для 3 строк:")
    print(loaded.predict(X.iloc[:3]).round(0))


if __name__ == "__main__":
    main()
