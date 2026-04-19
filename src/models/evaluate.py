"""Walk-forward cross-validation and forecast metrics.

Walk-forward evaluation is the correct protocol for time-series models:
* the training window grows (or slides) chronologically
* each fold predicts a future horizon and is scored against the hold-out
* no future information ever leaks into the training data

Metrics implemented: RMSE, MAE, MAPE.

The generic function `walk_forward_evaluate` takes a model factory and a
fit/predict strategy, so all four project models can be evaluated with
one piece of code.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs(y_true - y_pred)))


def mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean absolute percentage error, in percent.

    Rows where y_true == 0 are excluded to avoid division by zero. For
    Rossmann daily sales (closed days already filtered) this rarely
    discards anything.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = y_true != 0
    if mask.sum() == 0:
        return float("nan")
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {"rmse": rmse(y_true, y_pred), "mae": mae(y_true, y_pred),
            "mape": mape(y_true, y_pred)}


# ---------------------------------------------------------------------------
# Walk-forward folds
# ---------------------------------------------------------------------------

@dataclass
class Fold:
    """A single walk-forward split."""
    fold_id: int
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    train_idx: np.ndarray
    test_idx: np.ndarray


def make_walk_forward_folds(
    dates: pd.Series,
    initial_train_days: int,
    horizon: int,
    step: int,
) -> list[Fold]:
    """Generate chronologically-ordered walk-forward folds.

    Parameters
    ----------
    dates : pd.Series of datetime
        Sorted ascending.
    initial_train_days : int
        Minimum number of days in the first training window.
    horizon : int
        Forecast horizon in days.
    step : int
        How many days to advance between consecutive folds.
    """
    d = pd.to_datetime(dates).reset_index(drop=True)
    n = len(d)
    folds: list[Fold] = []
    fold_id = 0

    cursor = initial_train_days
    while cursor + horizon <= n:
        train_idx = np.arange(cursor)
        test_idx = np.arange(cursor, cursor + horizon)
        folds.append(Fold(
            fold_id=fold_id,
            train_end=d.iloc[cursor - 1],
            test_start=d.iloc[cursor],
            test_end=d.iloc[cursor + horizon - 1],
            train_idx=train_idx,
            test_idx=test_idx,
        ))
        fold_id += 1
        cursor += step

    return folds


# ---------------------------------------------------------------------------
# Evaluation loop
# ---------------------------------------------------------------------------

@dataclass
class EvalResult:
    model_name: str
    store: int
    fold_metrics: list[dict[str, float]] = field(default_factory=list)

    def summary(self) -> dict[str, float]:
        """Mean metrics across folds."""
        if not self.fold_metrics:
            return {"rmse": float("nan"), "mae": float("nan"), "mape": float("nan")}
        keys = self.fold_metrics[0].keys()
        return {k: float(np.mean([m[k] for m in self.fold_metrics])) for k in keys}


def walk_forward_evaluate(
    model_name: str,
    store: int,
    y: pd.Series,
    dates: pd.Series,
    fit_predict: Callable[[pd.Series, pd.Series, Fold], np.ndarray],
    folds: list[Fold],
) -> EvalResult:
    """Run walk-forward evaluation for one (model, store) combination.

    `fit_predict` is a closure: it receives (y, dates, fold) and returns
    an array of `len(fold.test_idx)` predictions. This delegates model-
    specific details (exogenous features, holidays) to the caller.
    """
    result = EvalResult(model_name=model_name, store=store)
    y_arr = np.asarray(y, dtype=float)

    for fold in folds:
        y_test = y_arr[fold.test_idx]
        try:
            y_pred = fit_predict(y, dates, fold)
            result.fold_metrics.append(compute_metrics(y_test, y_pred))
        except Exception as e:  # noqa: BLE001 — we want resilience here
            # Log but don't crash the whole evaluation
            print(f"[warn] {model_name} store={store} fold={fold.fold_id}: {e}")
            continue

    return result
