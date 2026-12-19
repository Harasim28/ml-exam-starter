# Короткие команды для демо. Запускать из корня репозитория.
# Данные уже лежат в data/raw/titanic.csv: без --force сеть не нужна.
PYTHON ?= python3
export PYTHONPATH := src

.PHONY: install data eda train predict test all clean

# Поставить зависимости (один раз; требуется интернет).
install:
	$(PYTHON) -m pip install -r requirements.txt
	$(PYTHON) -m pip install -e .

# Подготовить данные: взять готовый CSV или сгенерировать синтетику.
data:
	$(PYTHON) -m mlstarter fetch

# Построить reports/eda.md и графики.
eda:
	$(PYTHON) -m mlstarter eda

# Обучить модель, сохранить метрики и графики.
train:
	$(PYTHON) -m mlstarter train

# Предсказания по данным из конфига (или --input path).
predict:
	$(PYTHON) -m mlstarter predict --output predictions.csv

# Смоук-тесты пайплайна на синтетике (сеть не нужна).
test:
	$(PYTHON) -m pytest

# Полный цикл: данные -> EDA -> обучение.
all:
	$(PYTHON) -m mlstarter all

# Удалить сгенерированные артефакты.
clean:
	rm -rf artifacts/*.joblib artifacts/*.json artifacts/*.txt reports/figures/*.png predictions.csv .pytest_cache
