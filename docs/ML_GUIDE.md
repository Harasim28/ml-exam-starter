# ML за 4 часа: подробная шпаргалка

Это не учебник, а рабочий сценарий: что делать по шагам, какой код
копировать и как понять, что всё идёт нормально. Примеры не требуют
интернета: данные читаются из локального CSV, а в примерах используется
синтетика и встроенный `iris`.

Полные запускаемые скрипты лежат рядом:

- `examples/01_classification.py` — бинарная классификация;
- `examples/02_regression.py` — регрессия;
- `examples/03_multiclass.py` — мультикласс.

Запуск: `python examples/01_classification.py` (из корня репозитория).

---

## 0. Что вообще происходит

ML-проект — это четыре шага:

1. **EDA** — посмотреть на данные и понять, что в них есть.
2. **Подготовка** — выбрать признаки (X) и цель (y), заполнить пропуски,
   закодировать категории.
3. **Обучение** — показать модели примеры и проверить качество.
4. **Инференс** — применить модель к новым строкам.

Главные слова:

- **признак (feature)** — колонка-вход, по которой предсказываем;
- **цель (target)** — колонка, которую предсказываем;
- **train** — данные для обучения, **test** — для честной проверки;
- **переобучение (overfitting)** — модель выучила train наизусть и плохо
  работает на новых данных;
- **кросс-валидация (CV)** — несколько раз делим train на части и
  проверяем модель, чтобы оценка была устойчивой.

---

## 1. Первым делом: окружение и данные

Проверьте, что Python и библиотеки на месте:

```bash
python3 -c "import pandas, sklearn; print(pandas.__version__, sklearn.__version__)"
```

Если команда падает — библиотек нет. На экзамене без интернета
установить их нельзя, поэтому используйте то окружение, где они уже есть.

Положите CSV в `data/raw/` и откройте его:

```python
import pandas as pd

df = pd.read_csv("data/raw/my.csv")

print(df.shape)        # (строки, колонки)
print(df.head())       # первые 5 строк
print(df.dtypes)       # типы колонок
print(df.isna().sum()) # пропуски по колонкам
```

`object` в `dtypes` — это обычно строки/категории. `int64` и `float64` —
числа. `datetime64` — даты.

**Сразу проверьте:**
- сколько строк (меньше 100 — данных мало, выводы осторожные);
- есть ли колонка-идентификатор (`id`) — её нельзя давать модели;
- какая колонка является целью.

---

## 2. EDA: что смотреть и каким кодом

EDA — это ответы на вопросы, а не рисование ради графиков.

### 2.1. Пропуски

```python
missing = df.isna().mean().sort_values(ascending=False)
print(missing[missing > 0])
```

- меньше 5% — можно заполнить медианой/модой;
- 5–40% — заполнить и добавить флаг «пропуск»;
- больше 40–50% — колонку часто проще выбросить.

```python
# флаг пропуска (иногда сам факт пропуска — сигнал)
df["age_missing"] = df["age"].isna().astype(int)
```

### 2.2. Цель

```python
target = "label"

print(df[target].nunique())          # сколько уникальных значений
print(df[target].value_counts())     # баланс классов
print(df[target].describe())         # для числа: min/mean/max
```

Как понять тип задачи:

| Что видим | Задача |
| --- | --- |
| цель — строка (`yes/no`, `cat/dog`) | классификация |
| цель — число, уникальных значений мало (2–15) | классификация |
| из них ровно 2 значения | бинарная |
| из них больше 2 значений | мультикласс |
| цель — число, уникальных значений много | регрессия |
| цель — дата/время | прогноз временного ряда (отдельная история) |

Если сомневаетесь — посмотрите, что просят предсказать: класс или число.

### 2.3. Числовые признаки

```python
numeric = df.select_dtypes("number").columns.tolist()
print(df[numeric].describe().T)
```

Смотрите на `min`, `max`, `mean`, `std`:

- странные `min`/`max` (отрицательный возраст, цена 0) — возможны ошибки;
- сильный разброс — выбросы; деревья их терпят, линейные модели — нет;
- корреляции с целью:

```python
print(df[numeric].corr()[target].sort_values())
```

Корреляция показывает линейную связь, но не причинность. `0.9` между
двумя признаками — повод оставить один (мультиколлинеарность).

### Выбросы

Выброс — значение, сильно отличающееся от остальных. Сначала решите,
ошибка это или реальный редкий случай.

Правило 1.5 IQR (межквартильного размаха):

```python
numeric = df.select_dtypes("number").columns.tolist()

q1 = df[numeric].quantile(0.25)
q3 = df[numeric].quantile(0.75)
iqr = q3 - q1
low = q1 - 1.5 * iqr
high = q3 + 1.5 * iqr

outliers = (df[numeric] < low) | (df[numeric] > high)
print(outliers.sum())
print((outliers.mean() * 100).round(1))
```

z-score — для признаков, близких к нормальному распределению:

```python
from scipy.stats import zscore

z = zscore(df[numeric].fillna(df[numeric].median()))
print((abs(z) > 3).sum())
```

Боксплот показывает выбросы точками:

```python
import matplotlib.pyplot as plt

df[numeric].plot.box(rot=45, figsize=(8, 4))
plt.show()
```

Что делать:

- деревья (RandomForest, бустинги) к выбросам устойчивы — можно оставить;
- линейные модели чувствительны — обрезать по квантилям или
  логарифмировать (`np.log1p`);
- явные ошибки (возраст 200, цена 0) — исправить или заменить на NaN;
- не удалять автоматически: выброс может быть редким, но важным классом.

Обрезка по квантилям:

```python
low, high = df["price"].quantile([0.01, 0.99])
df["price"] = df["price"].clip(low, high)
```

В этом репозитории таблица выбросов по 1.5 IQR и боксплот уже
строятся автоматически: `reports/eda.md` и
`reports/figures/outliers.png`.

### 2.4. Категориальные признаки

```python
categorical = [c for c in df.columns if c not in numeric]
for col in categorical:
    if df[col].nunique() <= 20:
        print(col)
        print(df[col].value_counts(dropna=False))
```

Полезно сравнить цель по группам:

```python
# классификация: доля положительного класса
print(df.groupby("city")["clicked"].mean().sort_values())

# регрессия: средняя цена по группам
print(df.groupby("district")["price"].mean().sort_values())
```

### 2.5. Графики (минимум)

```python
import matplotlib.pyplot as plt

df["age"].hist(bins=30)
plt.title("Age")
plt.show()

df.boxplot(column="price", by="district")
plt.show()
```

Если график не нужен — не рисуйте. На защите важнее выводы.

---

## 3. Готовим X и y

```python
target = "label"
id_column = "id"          # если есть, иначе None

drop = [target] + ([id_column] if id_column else [])
X = df.drop(columns=drop)
y = df[target]
```

**Утечки (leakage)** — самая частая причина «слишком хороших» метрик:

- в X попала колонка, которой не будет на инференсе;
- в X попала информация из будущего (для временных рядов);
- цель замаскирована под признак (`target_copy`, `result`).

Если метрика идеальная (accuracy 0.99) — сначала ищите утечку.

### Train/test

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y if y.nunique() < 15 else None,
)
```

- `test_size=0.2` — 80% на обучение, 20% на проверку;
- `random_state` фиксирует разбиение, чтобы результат повторялся;
- `stratify=y` сохраняет пропорции классов (для классификации).

---

## 4. Препроцессинг + модель: один Pipeline

`Pipeline` — это важно: он гарантирует, что на инференсе применяются те же
преобразования, что при обучении.

```python
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

numeric = X.select_dtypes("number").columns.tolist()
categorical = [c for c in X.columns if c not in numeric]

preprocessor = ColumnTransformer(
    [
        (
            "num",
            Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]
            ),
            numeric,
        ),
        (
            "cat",
            Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore")),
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
                n_estimators=300,
                class_weight="balanced",
                random_state=42,
            ),
        ),
    ]
)
```

Что здесь происходит:

- числовые: медиана вместо пропусков, `StandardScaler` — приводит
  масштаб к одному виду (нужен линейным моделям, деревьям не мешает);
- категориальные: мода вместо пропусков, one-hot — превращает `city`
  в колонки `city_Москва`, `city_Казань`;
- `handle_unknown="ignore"` — если на инференсе встретится новая
  категория, модель не упадёт;
- `class_weight="balanced"` — помогает при дисбалансе классов.

### Какую модель выбрать

| Задача | Начните с | Потом попробуйте |
| --- | --- | --- |
| классификация | `RandomForestClassifier` | `HistGradientBoostingClassifier`, `LogisticRegression` |
| регрессия | `RandomForestRegressor` | `HistGradientBoostingRegressor`, `Ridge` |

Для линейных моделей (`LogisticRegression`, `Ridge`) масштабирование
обязательно. Деревья работают и без него.

### Baseline

Прежде чем радоваться, сравните с простым ориентиром:

```python
from sklearn.dummy import DummyClassifier

baseline = DummyClassifier(strategy="most_frequent")
baseline.fit(X_train, y_train)
print("baseline accuracy:", baseline.score(X_test, y_test))
```

Если модель не лучше baseline — что-то не так с признаками или задачей.

### Подбор гиперпараметров: GridSearchCV

Гиперпараметры (число деревьев, глубина, learning rate) не выучиваются
из данных — их перебирают. `GridSearchCV` проверяет все комбинации
с кросс-валидацией:

```python
from sklearn.model_selection import GridSearchCV

param_grid = {
    "clf__n_estimators": [100, 300],
    "clf__max_depth": [None, 10],
    "clf__min_samples_leaf": [1, 3],
}
search = GridSearchCV(
    model, param_grid, cv=cv, scoring="roc_auc", n_jobs=-1
)
search.fit(X_train, y_train)

print(search.best_params_)
print(f"best CV: {search.best_score_:.3f}")
best_model = search.best_estimator_
```

`clf__` — имя шага в `Pipeline`. Здесь 8 комбинаций × 5 фолдов = 40
обучений: быстро, но сетку из 50 комбинаций так перебирать уже долго.

### RandomizedSearchCV

Когда параметров много, перебирают случайные комбинации:

```python
from scipy.stats import randint
from sklearn.model_selection import RandomizedSearchCV

distributions = {
    "clf__n_estimators": randint(100, 500),
    "clf__max_depth": [None, 5, 10, 20],
    "clf__min_samples_leaf": randint(1, 5),
}
search = RandomizedSearchCV(
    model,
    distributions,
    n_iter=20,
    cv=cv,
    scoring="roc_auc",
    random_state=42,
    n_jobs=-1,
)
search.fit(X_train, y_train)
```

`n_iter=20` — сколько случайных комбинаций проверить. Лучший результат
не гарантирован, зато времени предсказуемо меньше.

### Optuna

`Optuna` подбирает параметры умнее, но может отсутствовать в окружении:

```python
import optuna

def objective(trial):
    params = {
        "clf__n_estimators": trial.suggest_int(
            "n_estimators", 100, 500, step=100
        ),
        "clf__max_depth": trial.suggest_int("max_depth", 3, 20),
        "clf__min_samples_leaf": trial.suggest_int(
            "min_samples_leaf", 1, 5
        ),
    }
    model.set_params(**params)
    return cross_val_score(
        model, X_train, y_train, cv=cv, scoring="roc_auc"
    ).mean()

study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=20)
print(study.best_params, study.best_value)
```

Правила подбора:

- подбираем **только на train**, test трогаем один раз в конце;
- маленькая сетка (2–3 параметра) — GridSearch, большая — Random/Optuna;
- прирост +0.005 не стоит усложнения и риска переобучения;
- на маленьком датасете (сотни строк) большой поиск легко переобучает.

### Сравнение моделей

Обучите 3–4 кандидата на одном CV и сравните средние метрики:

```python
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

candidates = {
    "logreg": LogisticRegression(
        max_iter=2000, class_weight="balanced"
    ),
    "rf": RandomForestClassifier(
        n_estimators=300, class_weight="balanced", random_state=42
    ),
    "hgb": HistGradientBoostingClassifier(random_state=42),
}

for name, estimator in candidates.items():
    pipe = Pipeline(
        [("prep", clone(preprocessor)), ("clf", estimator)]
    )
    scores = cross_val_score(
        pipe, X_train, y_train, cv=cv, scoring="roc_auc"
    )
    print(f"{name}: {scores.mean():.3f} +- {scores.std():.3f}")
```

`clone` нужен, чтобы каждый кандидат получил свой экземпляр
препроцессора, а не общий обученный.

| Модель | Когда брать |
| --- | --- |
| `LogisticRegression` | линейная связь, нужна интерпретация |
| `RandomForest` | надёжный baseline, устойчив к выбросам |
| `HistGradientBoosting` | сильный бустинг, быстрый, понимает NaN |
| `CatBoost` | много категорий, часто лучший на табличных данных |
| `LightGBM` / `XGBoost` | быстрые бустинги, если установлены |

### Voting и Stacking

```python
from sklearn.ensemble import StackingClassifier, VotingClassifier

voting = VotingClassifier(
    [("rf", rf), ("hgb", hgb), ("lr", lr)],
    voting="soft",  # усредняет вероятности
)
stack = StackingClassifier(
    [("rf", rf), ("hgb", hgb), ("lr", lr)],
    final_estimator=LogisticRegression(max_iter=1000),
    cv=5,
    n_jobs=-1,
)
```

- **Voting** — простое усреднение: `soft` усредняет вероятности,
  `hard` — голоса классов. Быстро и почти не переобучается.
- **Stacking** — мета-модель учится комбинировать базовые модели.
  Часто даёт +0.5–1%, но медленнее и менее интерпретируем.
- Сравнивайте ансамбль с лучшей одиночной моделью на одном CV.
  На маленьких данных выигрыш может быть случайным.

### Бустинги и CatBoost

Встроенный вариант без установки:

```python
from sklearn.ensemble import HistGradientBoostingClassifier

hgb = HistGradientBoostingClassifier(
    max_iter=300, learning_rate=0.05, random_state=42
)
```

CatBoost, LightGBM и XGBoost могут отсутствовать, а без интернета их
не поставить. Проверка перед использованием:

```python
try:
    from catboost import CatBoostClassifier
    cat = CatBoostClassifier(iterations=500, verbose=0, random_seed=42)
except ImportError:
    CatBoostClassifier = None
    print("CatBoost нет — используем HistGradientBoosting")
```

CatBoost умеет категориальные признаки нативно (`cat_features`), но
в нашем `Pipeline` с one-hot он тоже работает. Если CatBoost нет —
`HistGradientBoosting` из sklearn даёт близкий класс качества.

### Как не переобучить при подборе

- test не участвует в поиске — иначе метрика завышена;
- при малом датасете используйте маленькую сетку и `cv=5`;
- для совсем честной оценки — nested CV: внешний CV оценивает,
  внутренний подбирает. На 4 часах обычно достаточно «tune на train,
  один финальный test»;
- фиксируйте `random_state`, чтобы результат повторялся.

---

## 5. Обучение и кросс-валидация

```python
from sklearn.model_selection import StratifiedKFold, cross_val_score

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(
    model,
    X_train,
    y_train,
    cv=cv,
    scoring="roc_auc",   # метрика зависит от задачи
)
print(f"{scores.mean():.3f} +- {scores.std():.3f}")
```

Правила:

- CV считается **только на train**; test не трогаем до финала;
- для регрессии — `KFold` вместо `StratifiedKFold`;
- `scoring`: `accuracy`, `f1`, `f1_macro`, `roc_auc`,
  `neg_mean_absolute_error`, `r2`;
- большой разброс между фолдами (`std` > 0.1) — данных мало или
  классы сильно неравны.

После CV — финальное обучение на всём train:

```python
model.fit(X_train, y_train)
```

---

## 6. Оценка: что считать

### Бинарная классификация

```python
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
)

pred = model.predict(X_test)
proba = model.predict_proba(X_test)[:, 1]

print(classification_report(y_test, pred))
print(confusion_matrix(y_test, pred))
print("ROC AUC:", roc_auc_score(y_test, proba))
```

- **accuracy** — доля правильных ответов; обманчива при дисбалансе;
- **precision** — из предсказанных «1» сколько действительно «1»;
- **recall** — из всех реальных «1» сколько нашли;
- **F1** — баланс precision и recall;
- **ROC AUC** — качество ранжирования, не зависит от порога 0.5;
- **confusion matrix** — сколько ошибок какого типа.

При дисбалансе (90% «0») смотрите F1 и ROC AUC, а не accuracy.

### Мультикласс

```python
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

print(classification_report(y_test, pred))
print("F1 macro:", f1_score(y_test, pred, average="macro"))
print("precision macro:", precision_score(y_test, pred, average="macro"))
print("recall macro:", recall_score(y_test, pred, average="macro"))
print(confusion_matrix(y_test, pred))
```

`macro` — все классы важны одинаково; `weighted` — с учётом размера
класса. Если ROC AUC нужен для мультикласса:

```python
roc_auc_score(y_test, model.predict_proba(X_test), multi_class="ovr")
```

### Регрессия

```python
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

pred = model.predict(X_test)

print("MAE:", mean_absolute_error(y_test, pred))
print("RMSE:", mean_squared_error(y_test, pred) ** 0.5)
print("R2:", r2_score(y_test, pred))
```

- **MAE** — средняя ошибка в единицах цели (легко объяснить);
- **RMSE** — сильнее штрафует большие ошибки;
- **R²** — доля объяснённой дисперсии; 1 — идеал, 0 — как среднее.

В `sklearn` 1.8 у `mean_squared_error` нет `squared=False`, поэтому
корень берём вручную.

---

## 7. Сохранение и инференс

```python
import joblib

joblib.dump(model, "artifacts/model.joblib")
```

Загрузка и предсказание:

```python
model = joblib.load("artifacts/model.joblib")
new_df = pd.read_csv("data/raw/new.csv")

predictions = model.predict(new_df)

# бинарная классификация: вероятность положительного класса
probabilities = model.predict_proba(new_df)[:, 1]
```

`Pipeline` сам применит те же импутеры и one-hot. Главное — **те же
колонки**, что при обучении:

```python
missing = [c for c in X.columns if c not in new_df.columns]
if missing:
    raise ValueError(f"Нет колонок: {missing}")
```

Формат результата:

```python
import pandas as pd

result = pd.DataFrame(
    {
        "prediction": predictions,
        "probability": probabilities.round(4),
    }
)
result.to_csv("predictions.csv", index=False)
```

Для регрессии `probability` не нужна — только `prediction`.

### Если классов больше двух

`[:, 1]` работает только для двух классов. Для мультикласса:

```python
proba = model.predict_proba(new_df)     # (строки, число классов)
indices = proba.argmax(axis=1)          # индекс самого вероятного
predicted = model.classes_[indices]     # обратно в исходные метки
confidence = proba.max(axis=1)          # уверенность в ответе

result = pd.DataFrame(
    {
        "prediction": predicted,
        "confidence": confidence.round(4),
    }
)
result.to_csv("predictions.csv", index=False)
```

`model.classes_` хранит порядок классов, в котором обучалась модель.
Не заменяйте его своим списком — порядок может не совпасть.

---

## 8. Типовые ошибки и что делать

| Ошибка | Причина | Решение |
| --- | --- | --- |
| `could not convert string to float` | в X остались строки | one-hot / `OrdinalEncoder` |
| `Input contains NaN` | пропуски не заполнены | `SimpleImputer` в Pipeline |
| `Found unknown categories` | новая категория на инференсе | `handle_unknown="ignore"` |
| `X has n features, expected m` | другие колонки/порядок | подавать те же колонки, лучше через Pipeline |
| `continuous is not supported` | регрессия, а метрика классификации | другая метрика/модель |
| `y contains previously unseen labels` | строковая цель и несовпадение | `LabelEncoder` или `map` |
| accuracy 0.99 | утечка | убрать подозрительные колонки |
| все предсказания одного класса | дисбаланс | `class_weight`, F1, порог |
| `stratify` падает | в классе меньше 2 объектов | убрать `stratify` или объединить классы |

---

## 9. Свой датасет за три правки

1. Заменить путь:

```python
df = pd.read_csv("data/raw/my.csv")
```

2. Указать цель и id:

```python
target = "my_target"
id_column = "id"   # или None
```

3. Выбрать модель и метрику по типу задачи (таблица выше).

Дальше код из разделов 3–7 не меняется.

Если цель строковая, sklearn обычно справляется сам. Если нужен
фиксированный порядок классов:

```python
from sklearn.preprocessing import LabelEncoder

encoder = LabelEncoder()
y = encoder.fit_transform(df[target])
# обратно: encoder.inverse_transform(predictions)
```

---

## 10. План на 4 часа

| Время | Что делать |
| --- | --- |
| 0:00–0:20 | прочитать CSV, посмотреть `shape/head/dtypes/isna`, определить цель |
| 0:20–0:40 | EDA: пропуски, баланс цели, числовые и категориальные, 2–3 вывода |
| 0:40–1:00 | собрать X/y, сделать split, запустить baseline |
| 1:00–1:40 | Pipeline + первая модель, CV, метрики на test |
| 1:40–2:40 | улучшения: признаки, модель, параметры; сравнивать метрики |
| 2:40–3:10 | сохранить модель, прогнать инференс, проверить формат CSV |
| 3:10–3:40 | оформить выводы и графики |
| 3:40–4:00 | репетиция защиты: 5 слайдов/пунктов |

Не тратьте больше 20–30 минут на одну гипотезу. Лучше три простые
итерации, чем одна идеальная.

---

## 11. Что сказать на защите

1. **Данные:** сколько строк/колонок, что за цель, сколько пропусков.
2. **EDA:** 2–3 находки, например «женщины выживали чаще», «цена растёт
   с площадью», «Cabin пропущен в 77%».
3. **Подготовка:** пропуски — медиана/мода, категории — one-hot,
   всё внутри Pipeline.
4. **Модель:** что выбрали и почему; CV-метрика и test-метрика.
5. **Ограничения:** чего модель не умеет, где может ошибаться, что
   сделали бы дальше.

Если спросят «почему такая метрика» — отвечайте от задачи: при
дисбалансе F1, для регрессии MAE в единицах цели.

---

## 12. Мини-словарь

- **X / y** — матрица признаков и вектор цели.
- **fit** — обучить; **predict** — предсказать; **transform** — преобразовать.
- **Pipeline** — цепочка преобразований + модель как один объект.
- **CV** — кросс-валидация, оценка на нескольких разбиениях.
- **precision / recall** — точность попадания и полнота охвата.
- **ROC AUC** — вероятность, что модель поставит положительному примеру
  больший скор, чем отрицательному.
- **MAE / RMSE / R²** — метрики регрессии.
- **leakage** — утечка информации из test/будущего в обучение.
