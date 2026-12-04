PY ?= .venv/bin
ENERGY = $(PY)/energy-forecast

.PHONY: lint test smoke backtest serve pipeline

lint:
	$(PY)/ruff check src tests

test:
	$(PY)/python -m pytest -q

# Smoke test: prepare -> short backtest -> cost on the committed snapshot (see task 5.5).
smoke:
	$(ENERGY) smoke

backtest:
	$(ENERGY) backtest
	$(ENERGY) analyse

pipeline:
	$(ENERGY) pipeline

# Local inference service (see tasks 7.x).
serve:
	$(PY)/uvicorn energy_forecast.serving.app:app --reload
