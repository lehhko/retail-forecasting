"""Train final production models on the full per-store history.

After walk-forward evaluation identified the best models, this script
trains them once on each store's complete history and persists them for
the dashboard to load instantly.

Trained models (per store)
--------------------------
SARIMAX   — winner by RMSE/MAE/MAPE, with exogenous regressors
AutoARIMA — second-best, no exogenous (simpler alternative in UI)

Artifacts produced
------------------
models/
  store_{id}_sarimax.pkl
  store_{id}_arima.pkl
  fit_info.csv                 summary of fitted orders and training size
"""
from __future__ import annotations

import logging
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.models.arima_model import AutoARIMA
from src.models.sarima_model import SARIMAXModel

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

PROCESSED_DIR = Path("data/processed")
MODELS_DIR = Path("models")

EXOG_COLS = [
    "Promo", "SchoolHoliday", "IsWeekend",
    "is_month_start", "is_month_end", "is_promo_weekend",
]


def train_for_store(feat: pd.DataFrame, store: int) -> dict:
    """Train SARIMAX and AutoARIMA on the full history of one store."""
    s = feat.loc[feat["Store"] == store].sort_values("Date").reset_index(drop=True)
    y = s["Sales"]
    exog = s[EXOG_COLS]

    info = {"store": store, "n_train": len(s),
            "date_start": s["Date"].min(), "date_end": s["Date"].max()}

    # ARIMA
    t = time.time()
    arima = AutoARIMA(seasonal=False, max_p=3, max_q=3)
    arima.fit(y)
    joblib.dump(arima, MODELS_DIR / f"store_{store}_arima.pkl")
    info["arima_order"] = str(arima.order)
    info["arima_time_s"] = round(time.time() - t, 1)
    log.info("  ARIMA order=%s fitted in %.1fs", arima.order, info["arima_time_s"])

    # SARIMAX
    t = time.time()
    sarimax = SARIMAXModel(m=7, max_p=2, max_q=2, max_P=1, max_Q=1)
    sarimax.fit(y, exog=exog)
    # Save both the model and the exog column order for reproducible predict()
    joblib.dump({"model": sarimax, "exog_cols": EXOG_COLS},
                MODELS_DIR / f"store_{store}_sarimax.pkl")
    info["sarimax_order"] = str(sarimax.order)
    info["sarimax_time_s"] = round(time.time() - t, 1)
    log.info("  SARIMAX order=%s fitted in %.1fs",
             sarimax.order, info["sarimax_time_s"])

    return info


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    feat_path = PROCESSED_DIR / "features_top10.parquet"
    if not feat_path.exists():
        raise FileNotFoundError(
            f"{feat_path} not found — run feature engineering first."
        )

    log.info("Loading feature matrix...")
    feat = pd.read_parquet(feat_path)
    feat["Date"] = pd.to_datetime(feat["Date"])
    stores = sorted(feat["Store"].unique().tolist())
    log.info("Training final models for %d stores...", len(stores))

    t0 = time.time()
    rows = []
    for i, store in enumerate(stores, 1):
        log.info("[%d/%d] Store %d", i, len(stores), store)
        rows.append(train_for_store(feat, store))
    log.info("All stores done in %.1f min", (time.time() - t0) / 60)

    info_df = pd.DataFrame(rows)
    info_df.to_csv(MODELS_DIR / "fit_info.csv", index=False)
    log.info("Saved fit_info.csv with %d rows", len(info_df))


if __name__ == "__main__":
    main()
