.PHONY: help install data preprocess features train evaluate dashboard \
        docker-build docker-up docker-down docker-logs \
        test lint clean clean-data clean-models clean-all \
        notebook

# ================================================================
# Variables
# ================================================================
PYTHON := python
PIP := pip
IMAGE_NAME := retail-forecasting
IMAGE_TAG := latest
CONTAINER_NAME := retail-forecasting-dashboard

# ================================================================
# Help (default target)
# ================================================================
help:
	@echo ""
	@echo "Retail Inventory Forecasting — Makefile targets"
	@echo "================================================"
	@echo ""
	@echo "  Local development:"
	@echo "    install          Install Python dependencies"
	@echo "    data             Verify raw dataset is in place"
	@echo "    preprocess       Clean and merge raw data"
	@echo "    features         Build feature matrix"
	@echo "    train            Train all forecasting models"
	@echo "    evaluate         Run walk-forward evaluation"
	@echo "    dashboard        Launch Streamlit dashboard locally"
	@echo "    notebook         Start Jupyter Lab"
	@echo ""
	@echo "  Docker:"
	@echo "    docker-build     Build Docker image"
	@echo "    docker-up        Start dashboard container (detached)"
	@echo "    docker-down      Stop and remove container"
	@echo "    docker-logs      Tail container logs"
	@echo ""
	@echo "  Quality:"
	@echo "    test             Run pytest suite"
	@echo "    lint             Static checks"
	@echo ""
	@echo "  Cleanup:"
	@echo "    clean            Remove __pycache__ and .pytest_cache"
	@echo "    clean-data       Remove interim and processed data"
	@echo "    clean-models     Remove trained model artefacts"
	@echo "    clean-all        Full cleanup"
	@echo ""
	@echo "  Full pipeline:    make install && make preprocess && make features && make train && make dashboard"
	@echo ""

# ================================================================
# Local development
# ================================================================
install:
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt

data:
	@if [ ! -f data/raw/train.csv ] || [ ! -f data/raw/store.csv ]; then \
		echo "ERROR: Rossmann dataset not found in data/raw/"; \
		echo "Download from https://www.kaggle.com/competitions/rossmann-store-sales/data"; \
		echo "and place train.csv and store.csv into data/raw/"; \
		exit 1; \
	fi
	@echo "OK — raw dataset found."

preprocess: data
	$(PYTHON) -m src.data.preprocess

features:
	$(PYTHON) -m src.features.build

train:
	$(PYTHON) -m src.models.train

evaluate:
	$(PYTHON) -m src.models.evaluate

dashboard:
	streamlit run dashboard/app.py

notebook:
	jupyter lab --notebook-dir=notebooks

# ================================================================
# Docker
# ================================================================
docker-build:
	docker build -t $(IMAGE_NAME):$(IMAGE_TAG) .

docker-up:
	docker compose up -d
	@echo ""
	@echo "Dashboard is running at http://localhost:8501"
	@echo ""

docker-down:
	docker compose down

docker-logs:
	docker compose logs -f dashboard

# ================================================================
# Quality
# ================================================================
test:
	pytest tests/ -v

lint:
	$(PYTHON) -m py_compile src/data/*.py src/features/*.py src/models/*.py dashboard/*.py

# ================================================================
# Cleanup
# ================================================================
clean:
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".ipynb_checkpoints" -exec rm -rf {} + 2>/dev/null || true

clean-data:
	rm -f data/interim/*.parquet data/interim/*.csv
	rm -f data/processed/*.parquet data/processed/*.csv

clean-models:
	rm -f models/*.pkl models/*.json

clean-all: clean clean-data clean-models
	@echo "Full cleanup complete."
