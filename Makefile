PYTHON ?= python3
export PYTHONPATH := src

.PHONY: install data eda train predict test all clean

install:
	$(PYTHON) -m pip install -r requirements.txt
	$(PYTHON) -m pip install -e .

data:
	$(PYTHON) -m mlstarter fetch

eda:
	$(PYTHON) -m mlstarter eda

train:
	$(PYTHON) -m mlstarter train

predict:
	$(PYTHON) -m mlstarter predict --output predictions.csv

test:
	$(PYTHON) -m pytest

all:
	$(PYTHON) -m mlstarter all

clean:
	rm -rf artifacts/*.joblib artifacts/*.json artifacts/*.txt reports/figures/*.png predictions.csv .pytest_cache
