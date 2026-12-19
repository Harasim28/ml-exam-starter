"""Автоматический EDA-отчёт: таблицы, графики и выводы."""
from __future__ import annotations

from pathlib import Path
from typing import cast

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

matplotlib.use("Agg")

from .config import Config  # noqa: E402
from .data import ensure_data  # noqa: E402


def _md_table(frame: pd.DataFrame) -> str:
    columns = [str(c) for c in frame.columns]
    lines = [
        "| " + " | ".join(columns) + " |",
        "|" + "|".join(["---"] * len(columns)) + "|",
    ]
    for _, row in frame.iterrows():
        cells = []
        for value in row:
            if isinstance(value, (float, np.floating)):
                cells.append(f"{value:.2f}")
            elif pd.isna(value):
                cells.append("—")
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _save(fig: Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _missing_shares(df: pd.DataFrame) -> np.ndarray:
    counts = np.asarray(df.isna().to_numpy().sum(axis=0), dtype=float)
    return counts / len(df)


def _group_stats(
    df: pd.DataFrame,
    column: str,
    target: str,
) -> tuple[list[str], np.ndarray, np.ndarray]:
    grouped = df.groupby(column, dropna=False)[target].agg(
        ["size", "mean"]
    )
    labels = [str(index) for index in grouped.index]
    sizes = np.asarray(grouped["size"], dtype=int)
    rates = np.asarray(grouped["mean"], dtype=float)
    return labels, sizes, rates


def _plot_target(df: pd.DataFrame, target: str, path: Path) -> None:
    counts = df[target].value_counts().sort_index()
    labels = [str(index) for index in counts.index]
    values = np.asarray(counts.to_numpy(), dtype=int)
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.bar(labels, values)
    ax.set_title("Target balance")
    ax.set_ylabel("rows")
    for index, value in enumerate(values):
        ax.text(index, value, str(value), ha="center", va="bottom")
    _save(fig, path)


def _plot_missing(df: pd.DataFrame, path: Path) -> None:
    shares = _missing_shares(df)
    names = [str(c) for c in df.columns]
    keep = shares > 0
    names = [n for n, flag in zip(names, keep, strict=True) if flag]
    values = shares[keep]

    if not names:
        fig, ax = plt.subplots(figsize=(6, 2.5))
        ax.text(0.5, 0.5, "no missing values")
        ax.set_axis_off()
    else:
        order = np.argsort(values)
        fig, ax = plt.subplots(
            figsize=(6, max(2.5, 0.35 * len(names)))
        )
        ax.barh(
            [names[i] for i in order],
            [float(values[i]) for i in order],
        )
        ax.set_xlabel("share of missing")
    ax.set_title("Missing values")
    _save(fig, path)


def _plot_numeric(
    df: pd.DataFrame,
    numeric: list[str],
    path: Path,
) -> None:
    columns = numeric[:2]
    if not columns:
        return
    fig, axes = plt.subplots(
        1, len(columns), figsize=(5 * len(columns), 3.5), squeeze=False
    )
    for ax, column in zip(axes[0], columns, strict=True):
        ax.hist(df[column].dropna(), bins=30)
        ax.set_title(column)
    _save(fig, path)


def _outlier_table(
    df: pd.DataFrame, numeric: list[str]
) -> pd.DataFrame:
    """Считает выбросы по правилу 1.5 IQR для числовых колонок."""
    rows: list[dict[str, object]] = []
    for column in numeric:
        values = df[column].dropna()
        if values.empty:
            continue
        q1 = float(values.quantile(0.25))
        q3 = float(values.quantile(0.75))
        iqr = q3 - q1
        low = q1 - 1.5 * iqr
        high = q3 + 1.5 * iqr
        mask = (values < low) | (values > high)
        rows.append(
            {
                "column": column,
                "q1": round(q1, 2),
                "q3": round(q3, 2),
                "lower": round(low, 2),
                "upper": round(high, 2),
                "outliers": int(mask.sum()),
                "share": round(float(mask.mean()), 4),
            }
        )
    return pd.DataFrame(rows)


def _plot_outliers(
    df: pd.DataFrame,
    numeric: list[str],
    path: Path,
) -> None:
    columns = numeric[:8]
    if not columns:
        return
    fig, ax = plt.subplots(figsize=(max(6, 1.2 * len(columns)), 4))
    ax.boxplot(
        [df[column].dropna().to_numpy() for column in columns],
        tick_labels=[str(column) for column in columns],
    )
    ax.set_title("Outliers (boxplot)")
    ax.tick_params(axis="x", rotation=45)
    _save(fig, path)


def _plot_grouped(df: pd.DataFrame, target: str, path: Path) -> None:
    columns = [c for c in ("Sex", "Pclass") if c in df.columns]
    if not columns:
        return
    fig, axes = plt.subplots(
        1, len(columns), figsize=(4.5 * len(columns), 3.5), squeeze=False
    )
    for ax, column in zip(axes[0], columns, strict=True):
        labels, _, rates = _group_stats(df, column, target)
        order = np.argsort(rates)
        ax.bar(
            [labels[i] for i in order],
            [float(rates[i]) for i in order],
        )
        ax.set_ylim(0, 1)
        ax.set_title(f"{target} rate by {column}")
        ax.set_ylabel("rate")
    _save(fig, path)


def _plot_corr(
    df: pd.DataFrame,
    numeric: list[str],
    target: str,
    path: Path,
) -> None:
    columns = [c for c in numeric if c != target][:8]
    if len(columns) < 2:
        return
    corr = df.corr(method="pearson", numeric_only=True)
    all_names = [str(c) for c in corr.columns]
    names = columns + [target]
    positions = [all_names.index(name) for name in names]
    matrix = corr.to_numpy()[np.ix_(positions, positions)]

    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(matrix, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(
        range(len(names)), names, rotation=45, ha="right"
    )
    ax.set_yticks(range(len(names)), names)
    ax.set_title("Correlation")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    _save(fig, path)


def run(cfg: Config) -> Path:
    """Строит reports/eda.md и графики; возвращает путь к отчёту."""
    source = ensure_data(cfg)
    df = pd.read_csv(source)
    if cfg.target not in df.columns:
        raise ValueError(
            f"target column {cfg.target!r} not found in {source}"
        )

    cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    cfg.figures_dir.mkdir(parents=True, exist_ok=True)

    numeric = list(df.select_dtypes("number").columns)
    if cfg.id_column in numeric:
        numeric.remove(cfg.id_column)
    categorical = [c for c in df.columns if c not in numeric]

    _plot_target(
        df, cfg.target, cfg.figures_dir / "target_balance.png"
    )
    _plot_missing(df, cfg.figures_dir / "missing_values.png")
    _plot_numeric(
        df, numeric, cfg.figures_dir / "numeric_distributions.png"
    )
    _plot_grouped(
        df, cfg.target, cfg.figures_dir / "target_by_group.png"
    )
    _plot_corr(
        df, numeric, cfg.target, cfg.figures_dir / "correlation.png"
    )
    outlier_numeric = [c for c in numeric if c != cfg.target]
    _plot_outliers(
        df, outlier_numeric, cfg.figures_dir / "outliers.png"
    )

    positive_rate = float(df[cfg.target].mean())
    lines: list[str] = ["# EDA-отчёт", ""]
    lines.append(f"- Файл: `{source.name}`")
    lines.append(f"- Строк: **{len(df)}**, колонок: **{df.shape[1]}**")
    lines.append(f"- Целевая колонка: `{cfg.target}`")
    lines.append(f"- Доля положительного класса: **{positive_rate:.1%}**")
    lines.append("")

    lines += ["## 1. Обзор", "", "### Типы колонок", ""]
    dtypes_table = pd.DataFrame(
        {
            "column": [str(c) for c in df.columns],
            "dtype": [str(dtype) for dtype in df.dtypes],
        }
    )
    lines += [_md_table(dtypes_table), ""]

    shares = _missing_shares(df)
    names = [str(c) for c in df.columns]
    order = np.argsort(-shares)
    top_missing = [
        (names[i], float(shares[i]))
        for i in order
        if shares[i] > 0
    ][:10]
    lines += ["## 2. Пропуски", ""]
    if not top_missing:
        lines += ["Пропусков нет.", ""]
    else:
        missing_table = pd.DataFrame(
            {
                "column": [name for name, _ in top_missing],
                "share": [round(share, 4) for _, share in top_missing],
                "rows": [
                    int(round(share * len(df)))
                    for _, share in top_missing
                ],
            }
        )
        lines += [_md_table(missing_table), ""]
    lines += ["![missing](figures/missing_values.png)", ""]

    lines += ["## 3. Целевая переменная", ""]
    counts = df[cfg.target].value_counts().sort_index()
    target_table = pd.DataFrame(
        {
            "value": [str(index) for index in counts.index],
            "rows": np.asarray(counts.to_numpy(), dtype=int),
        }
    )
    target_table["share"] = (
        target_table["rows"] / len(df)
    ).round(4)
    lines += [_md_table(target_table), ""]
    lines += ["![target](figures/target_balance.png)", ""]

    lines += ["## 4. Числовые признаки", ""]
    if numeric:
        numeric_frame = cast(pd.DataFrame, df[numeric])
        desc = numeric_frame.describe().T
        desc.index.name = "column"
        desc_table = desc.reset_index().round(2)
        lines += [_md_table(desc_table), ""]
        lines += [
            "![distributions](figures/numeric_distributions.png)",
            "",
        ]

    lines += ["### Выбросы (правило 1.5 IQR)", ""]
    outlier_table = _outlier_table(df, outlier_numeric)
    if outlier_table.empty:
        lines += ["Числовых признаков нет.", ""]
    else:
        lines += [_md_table(outlier_table), ""]
        lines += ["![outliers](figures/outliers.png)", ""]

    lines += ["## 5. Категориальные признаки и целевая доля", ""]
    for column in categorical:
        nunique = df[column].nunique(dropna=False)
        if not 2 <= nunique <= 12:
            continue
        labels, sizes, rates = _group_stats(df, column, cfg.target)
        grouped_table = pd.DataFrame(
            {
                column: labels,
                "rows": sizes,
                "positive_rate": [round(float(r), 4) for r in rates],
            }
        )
        lines += [f"### `{column}`", ""]
        lines += [_md_table(grouped_table), ""]
    lines += ["![groups](figures/target_by_group.png)", ""]

    if len(numeric) >= 3:
        corr = df.corr(method="pearson", numeric_only=True)
        series = corr[cfg.target].drop(
            labels=[cfg.target], errors="ignore"
        )
        series = series.dropna()
        values = np.asarray(series.to_numpy(), dtype=float)
        labels = [str(index) for index in series.index]
        rank = np.argsort(np.abs(values))[::-1][:5]
        corr_table = pd.DataFrame(
            {
                "column": [labels[i] for i in rank],
                "corr": [round(float(values[i]), 3) for i in rank],
            }
        )
        lines += ["## 6. Корреляции с целью", ""]
        lines += [_md_table(corr_table), ""]
        lines += ["![corr](figures/correlation.png)", ""]

    lines += ["## 7. Выводы", ""]
    findings: list[str] = [
        f"- Базовый уровень: {positive_rate:.1%} положительных."
    ]
    if "Sex" in df.columns:
        labels, _, rates = _group_stats(df, "Sex", cfg.target)
        if len(rates) == 2:
            findings.append(
                f"- `Sex`: разрыв {rates.max():.0%} vs "
                f"{rates.min():.0%} — сильнейший категориальный сигнал."
            )
    if "Pclass" in df.columns:
        _, _, rates = _group_stats(df, "Pclass", cfg.target)
        if len(rates) >= 2:
            findings.append(
                f"- `Pclass`: от {rates.min():.0%} до "
                f"{rates.max():.0%}; класс связан с выживанием."
            )
    if numeric:
        corr = df.corr(method="pearson", numeric_only=True)
        series = corr[cfg.target].drop(
            labels=[cfg.target], errors="ignore"
        ).dropna()
        if not series.empty:
            values = np.asarray(series.to_numpy(), dtype=float)
            labels = [str(index) for index in series.index]
            strongest = int(np.argmax(np.abs(values)))
            findings.append(
                f"- Сильнейшая числовая связь: `{labels[strongest]}` "
                f"(r = {values[strongest]:.2f})."
            )
    if top_missing:
        parts = ", ".join(
            f"`{name}` {share:.1%}"
            for name, share in top_missing[:3]
        )
        findings.append(f"- Больше всего пропусков: {parts}.")
    findings.append(
        "- Выводы автоматические: перед защитой проверьте причинность "
        "и утечки данных."
    )
    lines += findings
    lines.append("")

    report_path = cfg.reports_dir / "eda.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[eda] wrote {report_path}")
    return report_path
