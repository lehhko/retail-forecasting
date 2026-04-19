"""Unit tests for src/features/build.py.

Focus areas
-----------
1. Lag correctness     : no cross-store leakage, proper temporal offset
2. Rolling correctness : shift(1) prevents target leakage
3. Calendar features   : correct flag values on known dates
4. Pipeline sanity     : no column loss, expected dummies
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features.build import (
    add_calendar_features,
    add_interactions,
    add_lag_features,
    add_rolling_features,
    build_feature_matrix,
    encode_categoricals,
)


@pytest.fixture
def toy_df() -> pd.DataFrame:
    """Small two-store, 30-day toy dataset covering all required columns."""
    dates = pd.date_range("2015-01-01", periods=30, freq="D")
    rows = []
    for store in (1, 2):
        for i, d in enumerate(dates):
            rows.append({
                "Store": store,
                "Date": d,
                "DayOfWeek": d.isoweekday(),
                "Sales": 1000 + store * 100 + i,  # deterministic
                "Customers": 100 + i,
                "Promo": i % 2,
                "StateHoliday": "0",
                "SchoolHoliday": 0,
                "StoreType": "a" if store == 1 else "b",
                "Assortment": "c",
                "IsWeekend": int(d.isoweekday() >= 6),
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Lag features
# ---------------------------------------------------------------------------

def test_lag_has_no_cross_store_leak(toy_df):
    """A lag for store 2 must never pull values from store 1."""
    out = add_lag_features(toy_df, "Store", "Sales", [7])
    # Store 2's first 7 rows must be NaN — no fallback to store 1 values
    first_s2 = out.loc[out["Store"] == 2].head(7)
    assert first_s2["sales_lag_7"].isna().all()


def test_lag_value_is_correct(toy_df):
    """sales_lag_7 on day T equals Sales on day T-7 for the same store."""
    out = add_lag_features(toy_df, "Store", "Sales", [7])
    s1 = out.loc[out["Store"] == 1].sort_values("Date").reset_index(drop=True)
    # Day index 7 should equal sales on day index 0
    assert s1.loc[7, "sales_lag_7"] == s1.loc[0, "Sales"]
    assert s1.loc[20, "sales_lag_7"] == s1.loc[13, "Sales"]


def test_multiple_lags_independent(toy_df):
    """Multiple lag columns are created and are numerically distinct."""
    out = add_lag_features(toy_df, "Store", "Sales", [7, 14, 28])
    for lag in (7, 14, 28):
        assert f"sales_lag_{lag}" in out.columns
    # Non-NaN rows have three different lag values
    full = out.dropna(subset=["sales_lag_28"]).head(1).iloc[0]
    assert full["sales_lag_7"] != full["sales_lag_14"] != full["sales_lag_28"]


# ---------------------------------------------------------------------------
# Rolling features — the leakage check
# ---------------------------------------------------------------------------

def test_rolling_does_not_include_current_day(toy_df):
    """Rolling mean on day T must NOT include Sales on day T."""
    out = add_rolling_features(toy_df, "Store", "Sales", [7])
    s1 = out.loc[out["Store"] == 1].sort_values("Date").reset_index(drop=True)

    # Day 8 rolling_mean_7 must be the mean of days 1..7 (excluding day 8)
    expected = s1.loc[1:7, "Sales"].mean()
    actual = s1.loc[8, "sales_rolling_mean_7"]
    assert np.isclose(actual, expected), (
        f"Leakage detected: rolling includes current day. "
        f"Expected {expected}, got {actual}"
    )


def test_rolling_std_present_only_for_window_7(toy_df):
    """Rolling std is only computed for the 7-day window by design."""
    out = add_rolling_features(toy_df, "Store", "Sales", [7, 28])
    assert "sales_rolling_std_7" in out.columns
    assert "sales_rolling_std_28" not in out.columns


# ---------------------------------------------------------------------------
# Calendar features
# ---------------------------------------------------------------------------

def test_calendar_flags_on_known_dates():
    df = pd.DataFrame({
        "Date": pd.to_datetime(["2015-01-01", "2015-01-31", "2015-03-31",
                                "2015-06-15"]),
    })
    out = add_calendar_features(df)
    assert out.loc[0, "is_month_start"] == 1
    assert out.loc[1, "is_month_end"] == 1
    assert out.loc[2, "is_quarter_end"] == 1
    assert out.loc[3, "day_of_month"] == 15


# ---------------------------------------------------------------------------
# Interactions
# ---------------------------------------------------------------------------

def test_promo_weekend_interaction():
    df = pd.DataFrame({"Promo": [0, 1, 1, 0], "IsWeekend": [1, 0, 1, 1]})
    out = add_interactions(df)
    assert list(out["is_promo_weekend"]) == [0, 0, 1, 0]


# ---------------------------------------------------------------------------
# Categorical encoding
# ---------------------------------------------------------------------------

def test_ohe_creates_expected_dummies(toy_df):
    out = encode_categoricals(toy_df)
    assert "StoreType_a" in out.columns
    assert "StoreType_b" in out.columns
    assert "Assortment_c" in out.columns
    # Original categorical columns removed
    assert "StoreType" not in out.columns


# ---------------------------------------------------------------------------
# End-to-end
# ---------------------------------------------------------------------------

def test_pipeline_runs_and_preserves_rows(toy_df):
    out = build_feature_matrix(toy_df)
    assert len(out) == len(toy_df)
    # All expected feature families present
    assert any(c.startswith("sales_lag_") for c in out.columns)
    assert any(c.startswith("sales_rolling_mean_") for c in out.columns)
    assert "is_promo_weekend" in out.columns
    assert "is_month_start" in out.columns
