"""Инженерия признаков и сборка sklearn-пайплайна."""
from __future__ import annotations

import re

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Титул из имени: "Braund, Mr. Owen Harris" -> "Mr".
_TITLE_RE = re.compile(r",\s*([^.]*)\.")
_KNOWN_TITLES = {"Mr", "Mrs", "Miss", "Master"}


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Добавляет Title, FamilySize, AgeMissing; исходные колонки не меняет."""
    out = df.copy()
    if "Name" in out.columns:
        # Редкие титулы (Dr, Rev, ...) сводим в один класс.
        titles = (
            out["Name"]
            .astype(str)
            .str.extract(_TITLE_RE, expand=False)
            .str.strip()
        )
        titles = titles.where(titles.isin(_KNOWN_TITLES), "Rare")
        out["Title"] = titles.fillna("Rare")
    if {"SibSp", "Parch"}.issubset(out.columns):
        # Семья = сам пассажир + родственники на борту.
        out["FamilySize"] = (
            out["SibSp"].fillna(0) + out["Parch"].fillna(0) + 1
        )
    if "Age" in out.columns:
        # Пропуск возраста сам по себе может быть сигналом.
        out["AgeMissing"] = out["Age"].isna().astype(int)
    return out


def feature_columns(
    df: pd.DataFrame,
    target: str,
    id_column: str | None = None,
) -> tuple[list[str], list[str]]:
    """Делит признаки на числовые и категориальные."""
    drop = {target} | ({id_column} if id_column else set())
    cols = [c for c in df.columns if c not in drop]
    numeric = [c for c in cols if pd.api.types.is_numeric_dtype(df[c])]
    categorical = [c for c in cols if c not in numeric]
    return numeric, categorical


def build_pipeline(
    numeric: list[str],
    categorical: list[str],
    *,
    n_estimators: int = 300,
    min_samples_leaf: int = 3,
    random_state: int = 42,
) -> Pipeline:
    """Препроцессинг + случайный лес в одном объекте."""
    numeric_steps = Pipeline(
        [
            # Медиана устойчива к выбросам, масштаб — к разбросу.
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_steps = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            # handle_unknown="ignore" не ломает predict на новых категориях.
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    min_frequency=5,
                    sparse_output=False,
                ),
            ),
        ]
    )
    transformers = []
    if numeric:
        transformers.append(("num", numeric_steps, numeric))
    if categorical:
        transformers.append(("cat", categorical_steps, categorical))

    preprocessor = ColumnTransformer(
        transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )
    classifier = RandomForestClassifier(
        n_estimators=n_estimators,
        min_samples_leaf=min_samples_leaf,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=-1,
    )
    return Pipeline(
        [("prep", preprocessor), ("clf", classifier)]
    )
