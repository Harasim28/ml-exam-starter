# EDA-отчёт

- Файл: `titanic.csv`
- Строк: **891**, колонок: **12**
- Целевая колонка: `Survived`
- Доля положительного класса: **38.4%**

## 1. Обзор

### Типы колонок

| column | dtype |
|---|---|
| PassengerId | int64 |
| Survived | int64 |
| Pclass | int64 |
| Name | object |
| Sex | object |
| Age | float64 |
| SibSp | int64 |
| Parch | int64 |
| Ticket | object |
| Fare | float64 |
| Cabin | object |
| Embarked | object |

## 2. Пропуски

| column | share | rows |
|---|---|---|
| Cabin | 0.77 | 687 |
| Age | 0.20 | 177 |
| Embarked | 0.00 | 2 |

![missing](figures/missing_values.png)

## 3. Целевая переменная

| value | rows | share |
|---|---|---|
| 0 | 549 | 0.62 |
| 1 | 342 | 0.38 |

![target](figures/target_balance.png)

## 4. Числовые признаки

| column | count | mean | std | min | 25% | 50% | 75% | max |
|---|---|---|---|---|---|---|---|---|
| Survived | 891.00 | 0.38 | 0.49 | 0.00 | 0.00 | 0.00 | 1.00 | 1.00 |
| Pclass | 891.00 | 2.31 | 0.84 | 1.00 | 2.00 | 3.00 | 3.00 | 3.00 |
| Age | 714.00 | 29.70 | 14.53 | 0.42 | 20.12 | 28.00 | 38.00 | 80.00 |
| SibSp | 891.00 | 0.52 | 1.10 | 0.00 | 0.00 | 0.00 | 1.00 | 8.00 |
| Parch | 891.00 | 0.38 | 0.81 | 0.00 | 0.00 | 0.00 | 0.00 | 6.00 |
| Fare | 891.00 | 32.20 | 49.69 | 0.00 | 7.91 | 14.45 | 31.00 | 512.33 |

![distributions](figures/numeric_distributions.png)

### Выбросы (правило 1.5 IQR)

| column | q1 | q3 | lower | upper | outliers | share |
|---|---|---|---|---|---|---|
| Pclass | 2.00 | 3.00 | 0.50 | 4.50 | 0 | 0.00 |
| Age | 20.12 | 38.00 | -6.69 | 64.81 | 11 | 0.02 |
| SibSp | 0.00 | 1.00 | -1.50 | 2.50 | 46 | 0.05 |
| Parch | 0.00 | 0.00 | 0.00 | 0.00 | 213 | 0.24 |
| Fare | 7.91 | 31.00 | -26.72 | 65.63 | 116 | 0.13 |

![outliers](figures/outliers.png)

## 5. Категориальные признаки и целевая доля

### `Sex`

| Sex | rows | positive_rate |
|---|---|---|
| female | 314 | 0.74 |
| male | 577 | 0.19 |

### `Embarked`

| Embarked | rows | positive_rate |
|---|---|---|
| C | 168 | 0.55 |
| Q | 77 | 0.39 |
| S | 644 | 0.34 |
| nan | 2 | 1.00 |

![groups](figures/target_by_group.png)

## 6. Корреляции с целью

| column | corr |
|---|---|
| Pclass | -0.34 |
| Fare | 0.26 |
| Parch | 0.08 |
| Age | -0.08 |
| SibSp | -0.04 |

![corr](figures/correlation.png)

## 7. Выводы

- Базовый уровень: 38.4% положительных.
- `Sex`: разрыв 74% vs 19% — сильнейший категориальный сигнал.
- `Pclass`: от 24% до 63%; класс связан с выживанием.
- Сильнейшая числовая связь: `Pclass` (r = -0.34).
- Больше всего пропусков: `Cabin` 77.1%, `Age` 19.9%, `Embarked` 0.2%.
- Выводы автоматические: перед защитой проверьте причинность и утечки данных.
