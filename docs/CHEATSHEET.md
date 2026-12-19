# Шпаргалка на демо

Подробный разбор каждого шага — в [`ML_GUIDE.md`](ML_GUIDE.md).

## 1. Запуск

```bash
make all        # данные -> EDA -> обучение
make test       # 4 смоук-теста
make predict    # predictions.csv
```

Если `make` недоступен:

```bash
PYTHONPATH=src python3 -m mlstarter all
PYTHONPATH=src python3 -m mlstarter predict --output predictions.csv
```

## 2. Порядок показа (около 5 минут)

1. `reports/eda.md` — обзор, пропуски, целевая переменная, выводы.
2. `reports/figures/target_by_group.png` — выживаемость по полу и классу.
3. `artifacts/metrics.json` — CV и test-метрики.
4. `predictions.csv` — результат инференса.
5. `notebooks/01_eda.ipynb` — если просят интерактив.

## 3. EDA: что сказать

- 891 строка, 12 колонок; цель `Survived`, 38.4% положительных.
- Пропуски: `Cabin` 77%, `Age` 20%, `Embarked` 0.2%.
- `Sex`: 74% женщин против 19% мужчин — главный сигнал.
- `Pclass`: 63% у 1-го класса, 24% у 3-го.
- Сильнейшая числовая связь — `Pclass` (r = -0.34).

## 4. Модель: что сказать

- Пайплайн: медиана + масштаб для чисел, мода + one-hot для категорий,
  затем `RandomForestClassifier`.
- 5-fold CV только на train, test — один раз в конце.
- Test: accuracy 0.83, F1 0.77, ROC AUC 0.85.
- Важность признаков — `reports/figures/feature_importance.png`
  (permutation importance на test).
- Если осталось время: `GridSearchCV` по 2–3 параметрам —
  см. `examples/04_tuning.py`.
- Стекинг и CatBoost — только при запасе времени; сравнивайте
  с одиночной моделью на одном CV.

## 5. Инференс

- `make predict` читает CSV, применяет те же фичи и пишет
  `prediction` (0/1) и `probability`.
- Без `--input` берётся путь из `configs/config.yaml`.
- Свой файл: `PYTHONPATH=src python3 -m mlstarter predict --input my.csv`.

## 6. Свой датасет

```yaml
data:
  source: csv
  path: data/raw/my.csv
  target: label
  id_column: id
```

Затем `make all`. Нужна бинарная цель `0/1`.

## 7. Если что-то не так

- `model not found` → сначала `make train`.
- `target column not found` → проверьте `data.target` в конфиге.
- `ModuleNotFoundError` → `PYTHONPATH=src` или `pip install -e .`.
- Нет интернета → это нормально: данные уже в репозитории.
