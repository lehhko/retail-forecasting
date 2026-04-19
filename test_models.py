"""Unit tests for src/models/baseline.py and src/models/evaluate.py.

Focus areas
-----------
1. SeasonalNaive correctness on known inputs
2. Metric computations (RMSE, MAE, MAPE edge cases)
3. Walk-forward folds: chronological ordering, no overlap, correct sizes
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.models.baseline import SeasonalNaive
from src.models.evaluate import (
    compute_metrics,
    mae,
    make_walk_forward_folds,
    mape,
    rmse,
)


# ---------------------------------------------------------------------------
# SeasonalNaive
# ---------------------------------------------------------------------------

def test_seasonal_naive_basic_cycle():
    """Forecast must repeat the last season for each future day."""
    y = np.arange(14)  # two full weeks
    model = SeasonalNaive(season_length=7).fit(y)
    preds = model.predict(horizon=7)
    # Last 7 observed values are 7..13 — forecast should equal those
    assert np.array_equal(preds, np.arange(7, 14))


def test_seasonal_naive_longer_horizon_cycles():
    """Forecasts longer than one season cycle the last season."""
    y = np.arange(7)
    model = SeasonalNaive(season_length=7).fit(y)
    preds = model.predict(horizon=10)
    # First 7 preds == y, next 3 wrap to y[0:3]
    assert np.array_equal(preds[:7], y)
    assert np.array_equal(preds[7:], y[:3])


def test_seasonal_naive_requires_minimum_history():
    model = SeasonalNaive(season_length=7)
    with pytest.raises(ValueError):
        model.fit(np.arange(5))


def test_seasonal_naive_predict_without_fit():
    with pytest.raises(RuntimeError):
        SeasonalNaive().predict(horizon=7)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def test_rmse_perfect_prediction_is_zero():
    y = np.array([1.0, 2.0, 3.0])
    assert rmse(y, y) == 0.0


def test_mae_known_value():
    y_true = np.array([1.0, 2.0, 3.0])
    y_pred = np.array([2.0, 2.0, 2.0])
    assert mae(y_true, y_pred) == pytest.approx((1 + 0 + 1) / 3)


def test_mape_excludes_zero_true():
    y_true = np.array([0.0, 100.0])
    y_pred = np.array([50.0, 110.0])
    # Only index 1 counted: |100-110| / 100 * 100 = 10%
    assert mape(y_true, y_pred) == pytest.approx(10.0)


def test_compute_metrics_returns_all_three():
    y_true = np.array([10.0, 20.0])
    y_pred = np.array([12.0, 18.0])
    m = compute_metrics(y_true, y_pred)
    assert set(m.keys()) == {"rmse", "mae", "mape"}


# ---------------------------------------------------------------------------
# Walk-forward folds
# ---------------------------------------------------------------------------

def test_walk_forward_fold_shape_and_count():
    dates = pd.Series(pd.date_range("2015-01-01", periods=100))
    folds = make_walk_forward_folds(dates, initial_train_days=50, horizon=10, step=10)
    # cursor starts at 50; folds produced while cursor + 10 <= 100
    # -> cursors: 50, 60, 70, 80, 90 -> 5 folds
    assert len(folds) == 5
    for f in folds:
        assert len(f.test_idx) == 10


def test_walk_forward_no_overlap_within_fold():
    dates = pd.Series(pd.date_range("2015-01-01", periods=50))
    folds = make_walk_forward_folds(dates, initial_train_days=20, horizon=5, step=5)
    for f in folds:
        # train and test indices must not intersect
        assert len(np.intersect1d(f.train_idx, f.test_idx)) == 0
        # test comes strictly after train
        assert f.train_idx.max() < f.test_idx.min()


def test_walk_forward_chronological_order():
    dates = pd.Series(pd.date_range("2015-01-01", periods=60))
    folds = make_walk_forward_folds(dates, initial_train_days=30, horizon=7, step=7)
    starts = [f.test_start for f in folds]
    assert starts == sorted(starts)


def test_walk_forward_returns_empty_when_not_enough_data():
    dates = pd.Series(pd.date_range("2015-01-01", periods=10))
    folds = make_walk_forward_folds(dates, initial_train_days=20, horizon=5, step=5)
    assert folds == []
