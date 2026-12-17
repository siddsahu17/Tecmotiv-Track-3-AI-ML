# Use the project venv if it exists, else whatever `python` is on PATH (e.g. inside Docker).
ifeq ($(OS),Windows_NT)
VENV_PY := .venv/Scripts/python.exe
else
VENV_PY := .venv/bin/python
endif
PYTHON ?= $(if $(wildcard $(VENV_PY)),$(VENV_PY),python)

.PHONY: install eda

install:
	$(PYTHON) -m pip install -r requirements.txt

# EDA: figures + reports/eda.md + reports/eda_summary.json, then execute the notebook so its outputs are saved.
eda:
	$(PYTHON) -m src.eda
	$(PYTHON) -m jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb
