# ml-exam-starter

Готовый шаблон для демо-экзамена по ML: **EDA → обучение → инференс** на
табличных данных. Всё воспроизводится одной командой, публичный датасет
Titanic лежит в репозитории, а при отсутствии сети пайплайн сам сгенерирует
синтетические данные.

## Что внутри

- автоматический EDA-отчёт с таблицами и графиками;
- препроцессинг в `sklearn.Pipeline` (пропуски, one-hot, масштабирование);
- стратифицированная кросс-валидация и финальная модель;
- метрики, confusion matrix и permutation importance;
- batch-инференс по CSV;
- pytest-смоук-тесты и GitHub Actions;
- подробная шпаргалка `docs/ML_GUIDE.md` и запускаемые примеры:
  классификация, регрессия, мультикласс, подбор гиперпараметров
  и стекинг (`examples/`).

## Быстрый старт

```bash
git clone https://github.com/Harasim28/ml-exam-starter.git
cd ml-exam-starter
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

make all        # данные -> EDA -> обучение
make predict    # предсказания по data/raw/titanic.csv
make test       # смоук-тесты
```

`make all` не требует установки пакета: Makefile выставляет `PYTHONPATH=src`.
Если нужен `python -m mlstarter` из любого каталога — выполните
`pip install -e .`.

## Без сети и без скачиваний

`data/raw/titanic.csv` уже лежит в репозитории, поэтому `make all`,
`make eda`, `make train`, `make predict` и `make test` не обращаются
в интернет. Сеть нужна только для `make data --force` (перекачать
датасет) и для первого `pip install`. Если зависимости уже стоят,
установку можно пропустить.

Пошаговый сценарий показа — в [`docs/CHEATSHEET.md`](docs/CHEATSHEET.md).
Подробный разбор EDA, обучения и инференса с рабочим кодом —
в [`docs/ML_GUIDE.md`](docs/ML_GUIDE.md).

## Что получится

| Путь | Что это |
| --- | --- |
| `reports/eda.md` | EDA-отчёт: обзор, пропуски, целевая переменная, корреляции, выводы |
| `reports/figures/*.png` | графики EDA и диагностика модели |
| `artifacts/model.joblib` | обученный пайплайн + метаданные |
| `artifacts/metrics.json` | CV и test-метрики |
| `artifacts/classification_report.txt` | precision/recall/F1 по классам |
| `predictions.csv` | результат `make predict` |

Пример метрик на Titanic (test 20%, `random_state=42`): accuracy ≈ 0.83,
ROC AUC ≈ 0.85. Точные значения — в `artifacts/metrics.json`; они зависят
от версии scikit-learn.

## Структура

```text
.
├── configs/config.yaml        # датасет, target, split, модель, пути
├── data/raw/titanic.csv       # публичные данные (можно заменить)
├── notebooks/01_eda.ipynb     # интерактивный EDA для показа
├── src/mlstarter/
│   ├── __main__.py            # CLI: fetch / eda / train / predict / all
│   ├── config.py              # YAML -> Config
│   ├── data.py                # загрузка, синтетика, fallback
│   ├── eda.py                 # отчёт и графики
│   ├── features.py            # фичи и sklearn-пайплайн
│   ├── train.py               # CV, обучение, артефакты
│   └── predict.py             # инференс
├── docs/
│   ├── CHEATSHEET.md          # сценарий показа на демо
│   └── ML_GUIDE.md            # подробная шпаргалка с кодом
├── examples/                  # классификация, регрессия, мультикласс,
│                              # подбор гиперпараметров и стекинг
├── tests/test_pipeline.py
├── Makefile
└── pyproject.toml
```

## Команды

```bash
make data       # скачать Titanic или сгенерировать синтетику
make eda        # reports/eda.md + графики
make train      # artifacts/model.joblib + метрики
make predict    # predictions.csv
make all        # data + eda + train
make test       # pytest
make clean      # удалить артефакты и предсказания
```

Без make:

```bash
PYTHONPATH=src python -m mlstarter fetch
PYTHONPATH=src python -m mlstarter eda
PYTHONPATH=src python -m mlstarter train
PYTHONPATH=src python -m mlstarter predict --output predictions.csv

# другой файл:
PYTHONPATH=src python -m mlstarter predict \
  --input data/raw/other.csv --output other_predictions.csv
```

## Свой датасет

Положите CSV в `data/raw/` и поправьте `configs/config.yaml`:

```yaml
data:
  source: csv
  path: data/raw/my_data.csv
  target: label          # имя целевой колонки
  id_column: id          # необязательно; попадёт в predictions.csv
```

Требования: табличный CSV и бинарная цель `0/1`. Числовые и
категориальные колонки определяются автоматически; пропуски заполняются
медианой или модой; редкие категории объединяются. Если есть колонка
`Name`, из неё извлекается `Title`; если есть `SibSp`/`Parch` —
считается `FamilySize`.

## Как устроен пайплайн

1. `data.py` читает CSV; при `source: titanic` скачивает публичный файл,
   а при ошибке сети генерирует Titanic-подобную синтетику.
2. `features.py` добавляет признаки и собирает `ColumnTransformer`:
   медиана + `StandardScaler` для чисел, мода + `OneHotEncoder` для
   категорий.
3. `train.py` делит данные стратифицированно, считает 5-fold CV,
   обучает `RandomForestClassifier`, пишет метрики и графики.
4. `predict.py` загружает `model.joblib`, применяет те же преобразования
   и пишет `prediction` + `probability`.
5. `eda.py` строит отчёт без внешних сервисов; notebook повторяет
   ключевые шаги для защиты.

## Воспроизводимость и ограничения

- `random_state` фиксирован в конфиге; split и CV детерминированы.
- Версии библиотек влияют на точные метрики — фиксируйте `requirements.txt`.
- Поддерживается бинарная классификация; мультикласс и регрессия —
  точки расширения, а не готовый функционал.
- Titanic — учебный датасет: выводы EDA автоматические, причинность они
  не доказывают. Для реальной задачи нужны проверка утечек, мониторинг
  дрейфа и отдельный сервинг.

## Лицензия и данные

Код — MIT (см. `LICENSE`). Датасет Titanic —
[datasciencedojo/datasets](https://github.com/datasciencedojo/datasets),
публичный учебный набор; при переиспользовании укажите источник.
