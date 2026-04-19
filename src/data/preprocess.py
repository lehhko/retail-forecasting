"""Preprocess raw Rossmann data into a clean analysis-ready table.

Steps
-----
1. Load train.csv and store.csv
2. Filter out closed-store days (Sales == 0 and Open == 0)
3. Merge store metadata onto daily rows
4. Impute missing values in store features
5. Engineer a few basic columns (Year, Month, WeekOfYear, IsWeekend)
6. Select the top-10 stores by total sales volume
7. Save full-cleaned table and top-10 subset to data/interim/ as parquet

Run as a module:
    python -m src.data.preprocess
or via:
    make preprocess
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.load import load_store, load_train

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

INTERIM_DIR = Path("data/interim")
TOP_N_STORES = 10


def clean_train(df: pd.DataFrame) -> pd.DataFrame:
    """Drop closed-store rows and rows with zero sales on open days."""
    initial = len(df)

    # Closed stores produce no demand signal — discard
    df = df.loc[df["Open"] == 1].copy()

    # A handful of rows have Sales == 0 despite Open == 1; treat as noise
    df = df.loc[df["Sales"] > 0].copy()

    # Normalize StateHoliday: '0' literal and numeric 0 both mean "no holiday"
    df["StateHoliday"] = df["StateHoliday"].fillna("0").replace({"0": "0"})

    log.info("clean_train: %d -> %d rows (%.1f%% kept)",
             initial, len(df), 100 * len(df) / initial)
    return df


def clean_store(df: pd.DataFrame) -> pd.DataFrame:
    """Impute missing store-level attributes.

    CompetitionDistance  — median imputation
    CompetitionOpenSince* — fill with dataset median year / month
    Promo2Since* and PromoInterval — absent when Promo2 == 0, fill with 0 / ''
    """
    df = df.copy()

    df["CompetitionDistance"] = df["CompetitionDistance"].fillna(
        df["CompetitionDistance"].median()
    )

    median_year = df["CompetitionOpenSinceYear"].median()
    median_month = df["CompetitionOpenSinceMonth"].median()
    df["CompetitionOpenSinceYear"] = df["CompetitionOpenSinceYear"].fillna(median_year)
    df["CompetitionOpenSinceMonth"] = df["CompetitionOpenSinceMonth"].fillna(median_month)

    df["Promo2SinceWeek"] = df["Promo2SinceWeek"].fillna(0)
    df["Promo2SinceYear"] = df["Promo2SinceYear"].fillna(0)
    df["PromoInterval"] = df["PromoInterval"].fillna("")

    return df


def merge_and_enrich(train: pd.DataFrame, store: pd.DataFrame) -> pd.DataFrame:
    """Join store metadata onto daily rows and add calendar features."""
    df = train.merge(store, on="Store", how="left")

    # Basic calendar features — more serious feature engineering lives in
    # src/features/build.py. These are universally useful for EDA.
    df["Year"] = df["Date"].dt.year
    df["Month"] = df["Date"].dt.month
    df["Day"] = df["Date"].dt.day
    df["WeekOfYear"] = df["Date"].dt.isocalendar().week.astype(int)
    df["IsWeekend"] = df["DayOfWeek"].isin([6, 7]).astype(int)

    # Sales-per-customer: a useful diagnostic quantity
    df["SalesPerCustomer"] = df["Sales"] / df["Customers"].replace(0, np.nan)

    return df


def pick_top_stores(df: pd.DataFrame, n: int = TOP_N_STORES) -> list[int]:
    """Return IDs of the `n` stores with the highest total sales."""
    totals = df.groupby("Store")["Sales"].sum().sort_values(ascending=False)
    top = totals.head(n).index.tolist()
    log.info("Top-%d stores by total sales: %s", n, top)
    return top


def main() -> None:
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)

    log.info("Loading raw data...")
    train = load_train()
    store = load_store()
    log.info("train.csv: %d rows | store.csv: %d rows", len(train), len(store))

    log.info("Cleaning...")
    train = clean_train(train)
    store = clean_store(store)

    log.info("Merging and enriching...")
    full = merge_and_enrich(train, store)
    log.info("Full merged table: %d rows, %d columns", *full.shape)

    top_stores = pick_top_stores(full, TOP_N_STORES)
    top = full.loc[full["Store"].isin(top_stores)].copy()
    log.info("Top-%d subset: %d rows", TOP_N_STORES, len(top))

    full_path = INTERIM_DIR / "sales_full.parquet"
    top_path = INTERIM_DIR / "sales_top10.parquet"

    full.to_parquet(full_path, index=False)
    top.to_parquet(top_path, index=False)

    log.info("Saved: %s (%.1f MB)", full_path, full_path.stat().st_size / 1e6)
    log.info("Saved: %s (%.1f MB)", top_path, top_path.stat().st_size / 1e6)
    log.info("Preprocessing complete.")


if __name__ == "__main__":
    main()
