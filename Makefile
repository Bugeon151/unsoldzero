PY ?= python
DATA ?= ../data

.PHONY: setup test lint data gate eval holdout new-store ablation web serve

setup:
	$(PY) -m pip install -e ".[dev]"

test:
	$(PY) -m pytest -q

lint:
	ruff check . && ruff format --check .

data:
	bash scripts/fetch_data.sh $(DATA)

# first pass: 14-day window, model fitted on 15,000 series
gate:
	$(PY) -m uz.gate --train $(DATA)/train.parquet --out results/gate.json

eval:
	$(PY) -m uz.gate --train $(DATA)/train.parquet $(DATA)/eval.parquet --test-days 7 \
		--fit-series 50000 --out results/eval_official.json

holdout:
	$(PY) -m uz.gate --train $(DATA)/train.parquet --test-days 14 --fit-series 50000 \
		--out results/holdout14_full.json

new-store:
	$(PY) -m uz.gate --train $(DATA)/train.parquet $(DATA)/eval.parquet --test-days 7 \
		--fit-series 50000 --holdout-stores 0.2 --portable --out results/new_store.json

# the official run again with stock status taken away from the model
ablation:
	$(PY) -m uz.gate --train $(DATA)/train.parquet $(DATA)/eval.parquet --test-days 7 \
		--fit-series 50000 --blind --out results/ablation_blind.json

web:
	$(PY) -m uz.export --data $(DATA)/train.parquet $(DATA)/eval.parquet --out docs/data
	$(PY) -m uz.summary

serve:
	$(PY) -m http.server 8000 --directory docs
