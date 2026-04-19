"""Feature engineering for retail sales forecasting.

Builds a model-ready feature matrix from the preprocessed top-10 subset.

Features produced
-----------------
Lag features      : sales_lag_{7, 14, 28}
Rolling statistics: sales_rolling_mean_{7, 28}, sales_rolling_std_7
Calendar flags    : is_month_start, is_month_end, is_quarter_end, day_of_month
Interaction       : is_promo_weekend
Categorical OHE   : StoreType_{a,b,c,d}, Assortment_{a,b,c}, StateHoliday_{0,a,b,c}

Critical invariants
-------------------
* Lags and rolling statistics are computed *per-store* after sorting by Date
  — any cross-store leakage invalidates forecasting results.
* Rolling windows use `shift(1)` so that a row never sees its own value
  (otherwise the model trivially overfits).
* Rows with NaNs in lag columns (first `max_lag` days per store) are
  retained and will be dropped at the train/test split stage.

Run as a module:
    python -m src.features.build
or via:
    make features
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

INTERIM_DIR = Path("data/interim")
PROCESSED_DIR = Path("data/processed")

LAGS = [7, 14, 28]
ROLLING_WINDOWS = [7, 28]


def add_lag_features(df: pd.DataFrame, group_col: str, target: str,
                     lags: list[int]) -> pd.DataFrame:
    """Append lag features for `target`, computed within each `group_col`.

    A lag of N days means: the value of `target` N days earlier for the
    *same* store. `groupby(...).shift(N)` is the correct primitive here —
    it never crosses store boundaries.
    """
    df = df.copy()
    for lag in lags:
        col = f"{target.lower()}_lag_{lag}"
        df[col] = df.groupby(group_col)[target].shift(lag)
    return df


def add_rolling_features(df: pd.DataFrame, group_col: str, target: str,
                         windows: list[int]) -> pd.DataFrame:
    """Append rolling-window mean/std of `target`, shifted by 1 row.

    The `shift(1)` before `.rolling(...)` is essential: it ensures that the
    feature for day T depends only on days <= T-1 (never on day T itself).
    Without the shift, the model leaks the target.
    """
    df = df.copy()
    for w in windows:
        shifted = df.groupby(group_col)[target].shift(1)
        df[f"{target.lower()}_rolling_mean_{w}"] = (
            shifted.groupby(df[group_col]).rolling(w, min_periods=1)
                   .mean().reset_index(level=0, drop=True)
        )
        if w == 7:
            df[f"{target.lower()}_rolling_std_{w}"] = (
                shifted.groupby(df[group_col]).rolling(w, min_periods=2)
                       .std().reset_index(level=0, drop=True)
            )
    return df


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add calendar flags useful for retail forecasting."""
    df = df.copy()
    d = df["Date"]
    df["day_of_month"] = d.dt.day
    df["is_month_start"] = d.dt.is_month_start.astype(int)
    df["is_month_end"] = d.dt.is_month_end.astype(int)
    df["is_quarter_end"] = d.dt.is_quarter_end.astype(int)
    return df


def add_interactions(df: pd.DataFrame) -> pd.DataFrame:
    """Cheap interaction features that often help tree-based baselines."""
    df = df.copy()
    df["is_promo_weekend"] = (df["Promo"] * df["IsWeekend"]).astype(int)
    return df


def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode the three categorical columns used by models.

    `drop_first=False` keeps all dummies — SARIMAX and Prophet handle
    collinear exogenous inputs via regularization, and one-hot without
    drop makes feature importance interpretation clearer in the dashboard.
    """
    df = df.copy()
    cats = ["StoreType", "Assortment", "StateHoliday"]
    df = pd.get_dummies(df, columns=cats, prefix=cats, drop_first=False, dtype=int)
    return df


def build_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """End-to-end feature pipeline applied to the top-10 subset."""
    df = df.sort_values(["Store", "Date"]).reset_index(drop=True)

    df = add_lag_features(df, group_col="Store", target="Sales", lags=LAGS)
    df = add_rolling_features(df, group_col="Store", target="Sales",
                              windows=ROLLING_WINDOWS)
    df = add_calendar_features(df)
    df = add_interactions(df)
    df = encode_categoricals(df)

    return df


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    src_path = INTERIM_DIR / "sales_top10.parquet"
    if not src_path.exists():
        raise FileNotFoundError(
            f"{src_path} not found — run preprocessing first "
            "(`python -m src.data.preprocess` or `make preprocess`)."
        )

    log.info("Loading preprocessed subset...")
    df = pd.read_parquet(src_path)
    log.info("Loaded: %d rows, %d columns", *df.shape)

    log.info("Building features...")
    feat = build_feature_matrix(df)
    log.info("Feature matrix: %d rows, %d columns", *feat.shape)

    # Report how many rows will be dropped by max-lag warm-up
    max_lag = max(LAGS)
    rows_with_lags = feat.dropna(subset=[f"sales_lag_{max_lag}"]).shape[0]
    log.info("Rows with all lag features populated: %d (dropped %d as warm-up)",
             rows_with_lags, len(feat) - rows_with_lags)

    out_path = PROCESSED_DIR / "features_top10.parquet"
    feat.to_parquet(out_path, index=False)
    log.info("Saved: %s (%.1f MB)", out_path, out_path.stat().st_size / 1e6)
    log.info("Feature engineering complete.")


if __name__ == "__main__":
    main()
