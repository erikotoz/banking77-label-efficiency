PY ?= python
export PYTHONPATH := src

.PHONY: install baseline train export analysis test lint serve docker all

install:          ## Install everything needed to reproduce the study
	$(PY) -m pip install -e ".[research,train,serve,dev]"

baseline:         ## TF-IDF + logistic regression on every label budget (CPU, ~1 min)
	$(PY) -m intent_efficiency.baseline

train:            ## Fine-tune ModernBERT-base on every label budget (GPU, ~12 min on an RTX 3090)
	$(PY) -m intent_efficiency.train

export:           ## ONNX export, INT8 quantisation and CPU latency benchmark
	$(PY) -m intent_efficiency.export

analysis:         ## Figures and summary tables
	$(PY) -m intent_efficiency.analysis

all: baseline train export analysis

test:
	$(PY) -m pytest -q

lint:
	ruff check src tests

serve:            ## Local API on http://localhost:8000/docs
	uvicorn intent_efficiency.serve:app --port 8000

docker:
	docker build -t banking77-intent .
	docker run --rm -p 8000:8000 banking77-intent
