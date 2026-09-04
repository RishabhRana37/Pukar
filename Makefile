.PHONY: setup gen-data normalize-data autolabel build-data teacher train eval export test clean lint

PYTHON ?= /opt/homebrew/bin/python3.11
VENV = .venv
VENV_PYTHON = $(VENV)/bin/python
VENV_PIP = $(VENV)/bin/pip
VENV_PYTEST = $(VENV)/bin/pytest
VENV_RUFF = $(VENV)/bin/ruff

setup:
	@echo "==> Setting up Python 3.11 virtual environment..."
	@if [ -x "$(PYTHON)" ]; then \
		$(PYTHON) -m venv $(VENV); \
	else \
		python3 -m venv $(VENV); \
	fi
	@$(VENV_PIP) install --upgrade pip setuptools wheel
	@$(VENV_PIP) install -r requirements.txt
	@echo "==> Setup complete. Virtual environment ready at $(VENV)."

gen-data:
	@echo "==> Generating multilingual crisis synthetic dataset via Groq (45-cell grid)..."
	@PYTHONPATH=. $(VENV_PYTHON) ml/data_gen/generate.py

normalize-data:
	@echo "==> Normalizing public crisis corpora (HumAID, CrisisNLP, Kaggle)..."
	@PYTHONPATH=. $(VENV_PYTHON) ml/datasets/normalize.py

autolabel:
	@echo "==> Autolabeling unannotated corpora with Groq teacher oracle & weak-supervision review queue..."
	@PYTHONPATH=. $(VENV_PYTHON) ml/data_gen/autolabel.py

build-data:
	@echo "==> Building consolidated training dataset (train/val/test splits + DATASET_CARD.md)..."
	@PYTHONPATH=. $(VENV_PYTHON) ml/datasets/build_dataset.py

teacher:
	@echo "==> Generating teacher soft probability labels for knowledge distillation..."
	@PYTHONPATH=. $(VENV_PYTHON) ml/model/teacher.py --mode groq

train:
	@echo "==> Training on-device lightweight student classifier..."
	@PYTHONPATH=. $(VENV_PYTHON) ml/model/train.py

eval:
	@echo "==> Running comprehensive test split evaluation, robustness probes & error dumps..."
	@PYTHONPATH=. $(VENV_PYTHON) ml/eval/evaluate.py
	@echo "==> Benchmarking latency (<30ms gate) and generating test vectors..."
	@PYTHONPATH=. $(VENV_PYTHON) ml/eval/benchmark.py
	@PYTHONPATH=. $(VENV_PYTHON) ml/eval/generate_test_vectors.py

export:
	@echo "==> Converting calibrated model to optimized INT8 TFLite bundle (<5MB gate)..."
	@PYTHONPATH=. $(VENV_PYTHON) ml/export/to_tflite.py
	@echo "==> Assembling complete Android handoff package in ml/export/handoff/..."
	@PYTHONPATH=. $(VENV_PYTHON) ml/export/bundle.py

test:
	@echo "==> Running test suite..."
	@PYTHONPATH=. $(VENV_PYTEST) -v tests/

lint:
	@echo "==> Running ruff linter..."
	@$(VENV_RUFF) check .

clean:
	@rm -rf $(VENV) ml/model/saved_model ml/export/artifacts ml/datasets/crisis_train.jsonl ml/datasets/processed ml/tokenizer/vocab.json .pytest_cache
	@find . -type d -name "__pycache__" -exec rm -rf {} +
