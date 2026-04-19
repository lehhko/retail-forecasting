"""SARIMAX forecasting with weekly seasonality and exogenous regressors.

SARIMAX extends ARIMA with:
* Seasonal component (P, D, Q, m) — captures weekly patterns via m=7
* Exogenous matrix X — allows injection of known future drivers such as
  promotions, holidays and calendar flags

For Rossmann data, the exogenous inputs are known in advance (store
managers schedule promotions and holidays are fixed), so SARIMAX can
legitimately use them at forecast time without leakage.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pmdarima as pm


class SARIMAXModel:
    """SARIMAX via pmdarima with weekly seasonality and optional exog regressors."""

    def __init__(
        self,
        m: int = 7,
        max_p: int = 3,
        max_q: int = 3,
        max_P: int = 2,
        max_Q: int = 2,
        max_d: int = 1,
        max_D: int = 1,
        stepwise: bool = True,
        suppress_warnings: bool = True,
    ) -> None:
        self.m = m
        self.max_p = max_p
        self.max_q = max_q
        self.max_P = max_P
        self.max_Q = max_Q
        self.max_d = max_d
        self.max_D = max_D
        self.stepwise = stepwise
        self.suppress_warnings = suppress_warnings
        self.model_: pm.arima.ARIMA | None = None
        self.exog_cols_: list[str] | None = None

    def fit(
        self,
        y: pd.Series,
        exog: pd.DataFrame | None = None,
    ) -> "SARIMAXModel":
        """Fit SARIMAX.

        `y` and `exog` must share the same index and length.
        """
        y_arr = np.asarray(y, dtype=float)
        X_arr = None
        if exog is not None:
            self.exog_cols_ = list(exog.columns)
            X_arr = exog.to_numpy(dtype=float)

        with warnings.catch_warnings():
            if self.suppress_warnings:
                warnings.simplefilter("ignore")
            self.model_ = pm.auto_arima(
                y_arr,
                X=X_arr,
                seasonal=True,
                m=self.m,
                max_p=self.max_p,
                max_q=self.max_q,
                max_P=self.max_P,
                max_Q=self.max_Q,
                max_d=self.max_d,
                max_D=self.max_D,
                stepwise=self.stepwise,
                suppress_warnings=self.suppress_warnings,
                error_action="ignore",
                trace=False,
            )
        return self

    def predict(
        self,
        horizon: int,
        exog_future: pd.DataFrame | None = None,
    ) -> np.ndarray:
        """Forecast `horizon` steps. `exog_future` needs matching columns."""
        if self.model_ is None:
            raise RuntimeError("Call fit() before predict().")

        X_fut = None
        if exog_future is not None:
            if self.exog_cols_ is None:
                raise ValueError(
                    "Model was fit without exog, but exog_future was given."
                )
            missing = set(self.exog_cols_) - set(exog_future.columns)
            if missing:
                raise ValueError(f"exog_future missing columns: {missing}")
            X_fut = exog_future[self.exog_cols_].to_numpy(dtype=float)

        return np.asarray(self.model_.predict(n_periods=horizon, X=X_fut))

    @property
    def order(self) -> tuple | None:
        if self.model_ is None:
            return None
        return (self.model_.order, self.model_.seasonal_order)

    def __repr__(self) -> str:
        if self.model_ is None:
            return "SARIMAXModel(unfitted)"
        return f"SARIMAXModel(order={self.model_.order}, seasonal={self.model_.seasonal_order})"
