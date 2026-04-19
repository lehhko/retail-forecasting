"""Raw data loading utilities.

Reads Rossmann `train.csv` and `store.csv` from data/raw/ with proper
dtype handling. German CSV quirks (dates, missing values) are handled here.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

RAW_DIR = Path("data/raw")


def load_train(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Load the daily-sales training table.

    Columns
    -------
    Store : int                 store identifier (1..1115)
    DayOfWeek : int             1 = Monday, 7 = Sunday
    Date : datetime64[ns]
    Sales : int                 daily turnover in euros (target)
    Customers : int             number of customers
    Open : int                  0 / 1 — store open that day
    Promo : int                 0 / 1 — daily promotion active
    StateHoliday : str          '0', 'a', 'b', 'c'
    SchoolHoliday : int         0 / 1
    """
    path = raw_dir / "train.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Download the Rossmann dataset from Kaggle "
            "and place train.csv into data/raw/."
        )

    # `low_memory=False` avoids mixed-type warnings on StateHoliday
    df = pd.read_csv(
        path,
        parse_dates=["Date"],
        dtype={"StateHoliday": "string"},
        low_memory=False,
    )
    return df


def load_store(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Load the store-metadata table (one row per store)."""
    path = raw_dir / "store.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Download the Rossmann dataset from Kaggle "
            "and place store.csv into data/raw/."
        )

    df = pd.read_csv(path)
    return df
