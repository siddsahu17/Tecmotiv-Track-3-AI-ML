# Usage: make install | install-ui | eda | run | predict INPUT=.. OUTPUT=.. | serve | ui | drift BATCH=.. | test | docker-build | docker-run
-include .env
export

ifeq ($(OS),Windows_NT)
VENV_PY := .venv/Scripts/python.exe
else
VENV_PY := .venv/bin/python
endif
# Use the project venv if it exists, else whatever `python` is on PATH (e.g. inside Docker).
PYTHON ?= $(if $(wildcard $(VENV_PY)),$(VENV_PY),python)
UV := $(shell command -v uv 2>/dev/null)
PORT ?= 8000
IMAGE ?= imdx
INPUT ?= tests/fixtures/fake_future.csv
OUTPUT ?= pred.csv
BATCH ?= tests/fixtures/fake_future.csv

.PHONY: install install-ui eda run predict serve ui drift test docker-build docker-run

install:
ifneq ($(UV),)
	uv venv --allow-existing --python 3.12 .venv
	uv pip install --python $(VENV_PY) -r requirements.txt
else
	python3 -m venv .venv || python -m venv .venv
	$(VENV_PY) -m pip install --upgrade pip
	$(VENV_PY) -m pip install -r requirements.txt
endif

# Optional Streamlit test UI (after make install)
install-ui:
ifneq ($(UV),)
	uv pip install --python $(VENV_PY) -r requirements-ui.txt
else
	$(VENV_PY) -m pip install -r requirements-ui.txt
endif

ui:
	$(PYTHON) -m streamlit run ui/app.py

# EDA: figures + reports/eda.md + reports/eda_summary.json, then execute the notebook so its outputs are saved.
eda:
	$(PYTHON) -m src.eda
	$(PYTHON) -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.record_timing=False notebooks/01_eda.ipynb

# Full retrain from data/train.csv: leakage demo, validation + models + calibration + final artifacts, June drift report.
run:
	$(PYTHON) -m src.leakage_demo
	$(PYTHON) -m src.train
	$(PYTHON) -m src.sensitivity
	$(PYTHON) drift_report.py --train data/train.csv --batch data/train.csv --time-split --out reports/drift_june.md

predict:
	$(PYTHON) -m src.predict --input $(INPUT) --output $(OUTPUT)

serve:
	$(PYTHON) -m uvicorn src.api:app --host 0.0.0.0 --port $(PORT)

drift:
	$(PYTHON) drift_report.py --train data/train.csv --batch $(BATCH) --out reports/drift_$(basename $(notdir $(BATCH))).md

test:
	$(PYTHON) -m pytest -q

docker-build:
	docker build -t $(IMAGE) .

docker-run:
	docker run --rm -p $(PORT):8000 -e PORT=8000 $(IMAGE)
