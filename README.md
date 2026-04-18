# Retail Inventory Forecasting

**Optimizing Retail Inventory Management via ARIMA, SARIMA and Prophet Time-Series Forecasting**

A business analytics project that forecasts daily sales for the top 10 Rossmann drug-store branches and translates those forecasts into inventory-replenishment recommendations. The project is fully reproducible: a single `docker compose up` command brings up an interactive Streamlit dashboard with model comparisons, diagnostics and inventory decisions.

## Business Problem

Retail chains must balance two competing costs: *stock-outs* (lost revenue, customer dissatisfaction) and *overstock* (capital tied up, spoilage, storage). Accurate daily demand forecasts are the foundation of replenishment policy. This project compares three classical and probabilistic time-series approaches on a real, complex retail dataset.

## Dataset

**Rossmann Store Sales** — Kaggle competition dataset covering 1 115 drug-store branches across Germany from January 2013 to July 2015.

| File | Rows | Description |
|---|---|---|
| `train.csv` | ~1 017 000 | Daily sales, customers, promotions and holiday flags per store |
| `store.csv` | 1 115 | Store-level metadata: store type, assortment, competition, promo-interval |

Key exogenous features used as regressors:
- `Promo` — daily promotion flag
- `StateHoliday`, `SchoolHoliday` — holiday indicators
- `CompetitionDistance`, `CompetitionOpenSince` — competitive pressure
- `Promo2`, `Promo2Since`, `PromoInterval` — continuing promotion

For this project the top 10 stores by total sales volume are selected to showcase forecasting across different store types while keeping training time manageable.

## Methodology

Four models are compared on a common walk-forward cross-validation scheme.

| Model | Purpose | Library |
|---|---|---|
| Seasonal Naive | Baseline — "last week's value" | numpy |
| ARIMA | Non-seasonal autoregression | statsmodels / pmdarima |
| SARIMAX | Seasonal + exogenous regressors | statsmodels |
| Prophet | Additive model with holidays & regressors | prophet |

**Evaluation metrics:** RMSE, MAE, MAPE, computed on a 42-day hold-out window using walk-forward validation with a 7-day step.

**Inventory translation:** forecasts are converted into recommended order quantities using a service-level approach — target fill rate of 95%, safety stock computed from forecast-error standard deviation and current lead-time assumption.

## Project Structure

```
retail-forecasting/
├── data/
│   ├── raw/              Original Kaggle CSVs (not in git)
│   ├── interim/          Cleaned and merged data
│   └── processed/        Feature matrix ready for training
├── models/               Pickled trained models and metrics
├── notebooks/            EDA and experimentation
├── src/
│   ├── data/             Loading and preprocessing
│   ├── features/         Feature engineering
│   ├── models/           Training and evaluation
│   └── visualization/    Plotting helpers
├── dashboard/            Streamlit application
├── tests/                Unit tests
├── reports/              Figures and final report
├── Dockerfile            Multi-stage production image
├── docker-compose.yml    One-command deployment
├── Makefile              Full lifecycle automation
└── requirements.txt      Pinned dependencies
```

## Quick Start

### Prerequisites

- Docker and Docker Compose, or
- Python 3.11 with `pip` for local execution
- The Rossmann dataset (`train.csv` and `store.csv`) downloaded manually from Kaggle into `data/raw/`

### Option 1 — Docker (recommended)

```bash
# Place train.csv and store.csv into data/raw/
make docker-build
make docker-up
# Open http://localhost:8501
```

Stop with `make docker-down`.

### Option 2 — Local Python

```bash
make install            # Install dependencies
make preprocess         # Clean and merge raw data
make features           # Build feature matrix
make train              # Train all models
make evaluate           # Walk-forward evaluation
make dashboard          # Launch Streamlit on :8501
```

### Full list of Makefile targets

Run `make help` for a complete reference.

## Dashboard

The Streamlit dashboard exposes four sections:

1. **Overview** — aggregated sales trends, seasonality decomposition, top stores
2. **Forecast** — per-store forecast with horizon slider and model selector
3. **Model Comparison** — metrics table and residual diagnostics across models
4. **Inventory Decisions** — recommended order quantities with service-level controls

## Reproducibility

- All dependencies pinned in `requirements.txt`
- Docker image based on `python:3.11-slim` for consistent runtime
- Random seeds fixed in training scripts
- Walk-forward splits deterministic

## Author

Alexey — Master's in Business Informatics, Plekhanov Russian University of Economics.
Course: *Business Analytics in Python Environment*.

## License

Educational project. Rossmann dataset © Rossmann, distributed via Kaggle competition terms.
