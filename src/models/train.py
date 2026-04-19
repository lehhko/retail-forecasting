"""Train and evaluate all forecasting models across the top-10 stores.

This module wires together the individual model wrappers and the
walk-forward evaluator. For each of the top-10 stores it runs four
models — SeasonalNaive, ARIMA, SARIMAX, Prophet — under the same
cross-validation protocol and saves per-fold metrics plus a summary
table.

Artifacts produced
------------------
models/metrics_per_fold.csv      one row per (model, store, fold)
models/metrics_summary.csv       aggregated metrics per model (across stores)
models/metrics_per_store.csv     aggregated metrics per (model, store)

Run as a module:
    python -m src.models.train
or via:
    make train
"""
from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.models.arima_model import AutoARIMA
from src.models.baseline import SeasonalNaive
from src.models.evaluate import (
    EvalResult,
    Fold,
    compute_metrics,
    make_walk_forward_folds,
)
# Prophet disabled due to environment-specific Stan-backend issues on
# Windows (prebuilt prophet_model.bin fails with stack-buffer-overrun).
# The wrapper in src/models/prophet_model.py is retained for future use.
# from src.models.prophet_model import ProphetModel, german_holidays_frame
from src.models.sarima_model import SARIMAXModel

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

PROCESSED_DIR = Path("data/processed")
MODELS_DIR = Path("models")

# Walk-forward configuration. With ~830 obs per store over ~2.5 years of
# open days, 600-day warm-up leaves room for 3 folds of 14-day horizon.
INITIAL_TRAIN_DAYS = 600
HORIZON = 14
STEP = 30

# Exogenous regressors used by SARIMAX and Prophet. These are known at
# forecast time (Promo is scheduled, holidays are calendar-fixed, etc.)
EXOG_COLS = [
    "Promo", "SchoolHoliday", "IsWeekend",
    "is_month_start", "is_month_end", "is_promo_weekend",
]


def _store_series(feat: pd.DataFrame, store: int) -> pd.DataFrame:
    s = feat.loc[feat["Store"] == store].sort_values("Date").reset_index(drop=True)
    return s


def evaluate_store(feat: pd.DataFrame, store: int) -> list[EvalResult]:
    """Run all four models on one store, return one EvalResult per model."""
    s = _store_series(feat, store)
    y = s["Sales"]
    dates = s["Date"]
    exog_all = s[EXOG_COLS]

    folds = make_walk_forward_folds(
        dates,
        initial_train_days=INITIAL_TRAIN_DAYS,
        horizon=HORIZON,
        step=STEP,
    )
    if not folds:
        log.warning("Store %d: no folds produced — skipping", store)
        return []

    results: list[EvalResult] = []

    # ---------- 1. Seasonal Naive ----------
    res = EvalResult(model_name="SeasonalNaive", store=store)
    for fold in folds:
        model = SeasonalNaive(season_length=7)
        model.fit(y.iloc[fold.train_idx])
        yhat = model.predict(len(fold.test_idx))
        res.fold_metrics.append(compute_metrics(y.iloc[fold.test_idx].to_numpy(), yhat))
    results.append(res)

    # ---------- 2. AutoARIMA ----------
    res = EvalResult(model_name="AutoARIMA", store=store)
    for fold in folds:
        try:
            model = AutoARIMA(seasonal=False, max_p=3, max_q=3)
            model.fit(y.iloc[fold.train_idx])
            yhat = model.predict(len(fold.test_idx))
            res.fold_metrics.append(compute_metrics(y.iloc[fold.test_idx].to_numpy(), yhat))
        except Exception as e:  # noqa: BLE001
            log.warning("AutoARIMA store=%d fold=%d: %s", store, fold.fold_id, e)
    results.append(res)

    # ---------- 3. SARIMAX ----------
    res = EvalResult(model_name="SARIMAX", store=store)
    for fold in folds:
        try:
            model = SARIMAXModel(m=7, max_p=2, max_q=2, max_P=1, max_Q=1)
            model.fit(
                y.iloc[fold.train_idx],
                exog=exog_all.iloc[fold.train_idx],
            )
            yhat = model.predict(
                horizon=len(fold.test_idx),
                exog_future=exog_all.iloc[fold.test_idx],
            )
            res.fold_metrics.append(compute_metrics(y.iloc[fold.test_idx].to_numpy(), yhat))
        except Exception as e:  # noqa: BLE001
            log.warning("SARIMAX store=%d fold=%d: %s", store, fold.fold_id, e)
    results.append(res)

    # ---------- 4. Prophet (disabled — see note at top of file) ----------
    # res = EvalResult(model_name="Prophet", store=store)
    # years = sorted({d.year for d in pd.to_datetime(dates)})
    # holidays = german_holidays_frame(years)
    # for fold in folds:
    #     try:
    #         model = ProphetModel(
    #             holidays=holidays,
    #             regressor_cols=EXOG_COLS,
    #         )
    #         model.fit(
    #             y=y.iloc[fold.train_idx],
    #             dates=dates.iloc[fold.train_idx],
    #             exog=exog_all.iloc[fold.train_idx],
    #         )
    #         yhat = model.predict(
    #             horizon=len(fold.test_idx),
    #             future_dates=dates.iloc[fold.test_idx],
    #             exog_future=exog_all.iloc[fold.test_idx],
    #         )
    #         res.fold_metrics.append(compute_metrics(y.iloc[fold.test_idx].to_numpy(), yhat))
    #     except Exception as e:  # noqa: BLE001
    #         log.warning("Prophet store=%d fold=%d: %s", store, fold.fold_id, e)
    # results.append(res)

    return results


def results_to_dataframes(
    all_results: list[EvalResult],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Flatten EvalResult list into three reporting DataFrames."""
    per_fold_rows = []
    per_store_rows = []
    for r in all_results:
        for i, m in enumerate(r.fold_metrics):
            per_fold_rows.append({"model": r.model_name, "store": r.store,
                                  "fold": i, **m})
        summ = r.summary()
        per_store_rows.append({"model": r.model_name, "store": r.store,
                               "n_folds": len(r.fold_metrics), **summ})

    per_fold = pd.DataFrame(per_fold_rows)
    per_store = pd.DataFrame(per_store_rows)
    summary = (per_store
               .groupby("model")[["rmse", "mae", "mape"]]
               .mean()
               .round(2)
               .sort_values("rmse"))
    return per_fold, per_store, summary


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    feat_path = PROCESSED_DIR / "features_top10.parquet"
    if not feat_path.exists():
        raise FileNotFoundError(
            f"{feat_path} not found — run feature engineering first "
            "(`python -m src.features.build`)."
        )

    log.info("Loading feature matrix...")
    feat = pd.read_parquet(feat_path)
    feat["Date"] = pd.to_datetime(feat["Date"])
    stores = sorted(feat["Store"].unique().tolist())
    log.info("Feature matrix: %d rows, stores=%s", len(feat), stores)

    all_results: list[EvalResult] = []
    t0 = time.time()
    for i, store in enumerate(stores, 1):
        log.info("[%d/%d] Store %d...", i, len(stores), store)
        t = time.time()
        all_results.extend(evaluate_store(feat, store))
        log.info("    ...done in %.1fs", time.time() - t)
    log.info("All stores processed in %.1f min", (time.time() - t0) / 60)

    per_fold, per_store, summary = results_to_dataframes(all_results)

    per_fold.to_csv(MODELS_DIR / "metrics_per_fold.csv", index=False)
    per_store.to_csv(MODELS_DIR / "metrics_per_store.csv", index=False)
    summary.to_csv(MODELS_DIR / "metrics_summary.csv")

    log.info("\n===== Summary (mean across stores, sorted by RMSE) =====\n%s", summary)
    log.info("\nArtifacts saved to %s/", MODELS_DIR)


if __name__ == "__main__":
    main()
