"""Данные: публичный Titanic, синтетический fallback или свой CSV."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from .config import Config

TITANIC_COLUMNS = [
    "PassengerId",
    "Survived",
    "Pclass",
    "Name",
    "Sex",
    "Age",
    "SibSp",
    "Parch",
    "Ticket",
    "Fare",
    "Cabin",
    "Embarked",
]
TITANIC_URL = (
    "https://raw.githubusercontent.com/datasciencedojo/"
    "datasets/master/titanic.csv"
)


def make_synthetic(n: int = 891, seed: int = 42) -> pd.DataFrame:
    """Titanic-подобный набор, чтобы демо работало без сети."""
    rng = np.random.default_rng(seed)
    pclass = rng.choice([1, 2, 3], n, p=[0.24, 0.21, 0.55])
    sex = rng.choice(["male", "female"], n, p=[0.65, 0.35])
    age = np.clip(rng.normal(29.7, 14.5, n), 0.4, 80.0)
    sibsp = rng.poisson(0.52, n)
    parch = rng.poisson(0.38, n)
    fare = np.round(np.exp(rng.normal(2.6, 1.0, n)), 4) + 0.5
    embarked = rng.choice(["S", "C", "Q"], n, p=[0.72, 0.19, 0.09])
    cabin = np.array(
        [f"C{value}" for value in rng.integers(1, 150, n)],
        dtype=object,
    )
    cabin[rng.random(n) < 0.77] = np.nan

    title = np.where(
        (sex == "male") & (age < 15),
        "Master",
        np.where(sex == "male", "Mr", np.where(age < 18, "Miss", "Mrs")),
    )
    surnames = rng.choice(
        ["Braund", "Cumings", "Heikkinen", "Futrelle", "Allen", "Moran"],
        n,
    )
    firsts = rng.choice(
        ["Owen", "John", "Laina", "Jacques", "William", "James"],
        n,
    )

    logit = (
        -1.1
        + 2.5 * (sex == "female")
        - 0.85 * (pclass == 3)
        + 0.45 * (pclass == 1)
        - 0.022 * (age - 30)
        + 0.25 * np.log1p(fare)
        + 0.15 * (sibsp + parch > 0)
    )
    survived = (rng.random(n) < 1.0 / (1.0 + np.exp(-logit))).astype(int)

    df = pd.DataFrame(
        {
            "PassengerId": np.arange(1, n + 1),
            "Survived": survived,
            "Pclass": pclass,
            "Name": [
                f"{s}, {t}. {f}"
                for s, t, f in zip(surnames, title, firsts, strict=True)
            ],
            "Sex": sex,
            "Age": np.where(rng.random(n) < 0.2, np.nan, np.round(age, 1)),
            "SibSp": sibsp,
            "Parch": parch,
            "Ticket": [f"T{i:05d}" for i in range(n)],
            "Fare": fare,
            "Cabin": cabin,
            "Embarked": embarked,
        }
    )
    df.loc[rng.random(n) < 0.02, "Embarked"] = np.nan
    return df.reindex(columns=TITANIC_COLUMNS)


def download(url: str, dest: Path, timeout: float = 30.0) -> None:
    """Атомарно скачивает CSV: сначала во временный .part."""
    if not url.startswith(("http://", "https://")):
        raise ValueError(f"unsupported URL scheme: {url!r}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    response = requests.get(url, timeout=timeout)
    response.raise_for_status()
    tmp.write_bytes(response.content)
    tmp.replace(dest)


def ensure_data(cfg: Config, force: bool = False) -> Path:
    """Возвращает путь к CSV, скачивая или генерируя его при необходимости."""
    if cfg.source == "csv":
        if not cfg.raw_path.exists():
            raise FileNotFoundError(
                f"source: csv, но файл не найден: {cfg.raw_path}"
            )
        print(f"[data] using {cfg.raw_path}")
        return cfg.raw_path

    # Офлайн-режим: готовый файл важнее сети.
    if cfg.raw_path.exists() and not force:
        print(f"[data] using {cfg.raw_path}")
        return cfg.raw_path

    if cfg.source == "synthetic":
        df = make_synthetic(seed=cfg.random_state)
    else:
        url = cfg.url or TITANIC_URL
        try:
            print(f"[data] downloading {url}")
            download(url, cfg.raw_path)
            return cfg.raw_path
        except Exception as exc:  # noqa: BLE001 - нужен офлайн-fallback
            if cfg.raw_path.exists():
                print(
                    f"[data] download failed ({exc}); "
                    f"keeping existing {cfg.raw_path}",
                    file=sys.stderr,
                )
                return cfg.raw_path
            print(
                f"[data] download failed ({exc}); "
                "falling back to synthetic data",
                file=sys.stderr,
            )
            # Синтетика повторяет схему Titanic — пайплайн не меняется.
            df = make_synthetic(seed=cfg.random_state)

    df.to_csv(cfg.raw_path, index=False)
    print(f"[data] wrote {cfg.raw_path} ({len(df)} rows)")
    return cfg.raw_path
