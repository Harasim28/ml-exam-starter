"""Инференс сохранённой модели по CSV."""
from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

from .config import Config
from .features import add_features


def run(
    cfg: Config,
    input_path: str | Path,
    output_path: str | Path,
) -> Path:
    """Пишет CSV с prediction и probability; возвращает путь."""
    if not cfg.model_path.exists():
        raise FileNotFoundError(
            f"model not found: {cfg.model_path}; "
            "run `python -m mlstarter train` first"
        )
    bundle = joblib.load(cfg.model_path)
    pipeline = bundle["pipeline"]

    frame = pd.read_csv(input_path)
    if cfg.target in frame.columns:
        frame = frame.drop(columns=[cfg.target])
    # Те же фичи, что при обучении: Title, FamilySize, AgeMissing.
    prepared = add_features(frame)

    # Явная проверка колонок: ошибка должна быть понятной.
    missing = [
        column
        for column in bundle["features"]
        if column not in prepared.columns
    ]
    if missing:
        raise ValueError(f"missing input columns: {missing}")

    probabilities = pipeline.predict_proba(
        prepared[bundle["features"]]
    )[:, 1]
    output = pd.DataFrame(
        {
            "prediction": (probabilities >= 0.5).astype(int),
            "probability": probabilities.round(4),
        }
    )
    id_column = bundle.get("id_column")
    if id_column and id_column in frame.columns:
        output.insert(0, id_column, frame[id_column].to_numpy())

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False)
    print(
        f"[predict] {len(output)} rows -> {output_path} "
        f"(positive rate {output['prediction'].mean():.1%})"
    )
    return output_path
