IMAGE ?= ml-trainer
PYTHON ?= python

.PHONY: build run test lint data figures

build:
	docker build -t $(IMAGE) .

run:
	mkdir -p out
	docker run --rm -v "$(CURDIR)/data:/app/data:ro" -v "$(CURDIR)/out:/app/out" $(IMAGE)

test:
	$(PYTHON) -m pytest

lint:
	$(PYTHON) -m ruff check .

data:
	$(PYTHON) scripts/prepare_data.py

figures:
	$(PYTHON) scripts/plot_metrics.py
