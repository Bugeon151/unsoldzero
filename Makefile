PY ?= python
DATA ?= ../data

.PHONY: setup test lint data gate

setup:
	$(PY) -m pip install -e ".[dev]"

test:
	$(PY) -m pytest -q

lint:
	ruff check . && ruff format --check .

data:
	bash scripts/fetch_data.sh $(DATA)

gate:
	$(PY) -m uz.gate --train $(DATA)/train.parquet --out results/gate.json
