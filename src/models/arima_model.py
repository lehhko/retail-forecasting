"""ARIMA forecasting via pmdarima's auto_arima.

auto_arima performs a stepwise search over (p, d, q) orders, selecting
the combination that minimizes AIC. It is the pragmatic default for
classical univariate ARIMA on a new time series.

This wrapper keeps the same fit/predict interface as SeasonalNaive, so
that the evaluation loop can treat all models uniformly.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pmdarima as pm


class AutoARIMA:
    """Thin wrapper around pmdarima.auto_arima with a stable interface."""

    def __init__(
        self,
        seasonal: bool = False,
        m: int = 1,
        max_p: int = 5,
        max_q: int = 5,
        max_d: int = 2,
        suppress_warnings: bool = True,
        stepwise: bool = True,
    ) -> None:
        self.seasonal = seasonal
        self.m = m
        self.max_p = max_p
        self.max_q = max_q
        self.max_d = max_d
        self.suppress_warnings = suppress_warnings
        self.stepwise = stepwise
        self.model_: pm.arima.ARIMA | None = None

    def fit(self, y: pd.Series | np.ndarray) -> "AutoARIMA":
        y = np.asarray(y, dtype=float)
        with warnings.catch_warnings():
            if self.suppress_warnings:
                warnings.simplefilter("ignore")
            self.model_ = pm.auto_arima(
                y,
                seasonal=self.seasonal,
                m=self.m,
                max_p=self.max_p,
                max_q=self.max_q,
                max_d=self.max_d,
                stepwise=self.stepwise,
                suppress_warnings=self.suppress_warnings,
                error_action="ignore",
                trace=False,
            )
        return self

    def predict(self, horizon: int) -> np.ndarray:
        if self.model_ is None:
            raise RuntimeError("Call fit() before predict().")
        return np.asarray(self.model_.predict(n_periods=horizon))

    @property
    def order(self) -> tuple[int, int, int] | None:
        return self.model_.order if self.model_ is not None else None

    def __repr__(self) -> str:
        if self.model_ is None:
            return "AutoARIMA(unfitted)"
        return f"AutoARIMA(order={self.order})"
