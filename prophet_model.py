"""Prophet forecasting model with custom holidays and extra regressors.

Prophet is an additive time-series model that decomposes a series into
trend, seasonality and holiday components. It is robust to missing values
and outliers, and accepts arbitrary user-supplied regressors — a natural
fit for retail data with known promotions and holidays.

This wrapper mirrors the fit/predict interface of the other models so the
evaluation loop stays uniform.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

# Prophet writes a lot of INFO logs during fitting — silence them
logging.getLogger("prophet").setLevel(logging.WARNING)
logging.getLogger("cmdstanpy").setLevel(logging.WARNING)


class ProphetModel:
    """Prophet wrapper aligned with the project's fit(y, exog) interface."""

    def __init__(
        self,
        daily_seasonality: bool = False,
        weekly_seasonality: bool = True,
        yearly_seasonality: bool = True,
        holidays: pd.DataFrame | None = None,
        regressor_cols: list[str] | None = None,
    ) -> None:
        # Lazy import — Prophet is heavy to load
        from prophet import Prophet
        self._Prophet = Prophet

        self.daily_seasonality = daily_seasonality
        self.weekly_seasonality = weekly_seasonality
        self.yearly_seasonality = yearly_seasonality
        self.holidays = holidays
        self.regressor_cols = regressor_cols or []
        self.model_ = None
        self.last_date_: pd.Timestamp | None = None

    def fit(
        self,
        y: pd.Series,
        dates: pd.Series,
        exog: pd.DataFrame | None = None,
    ) -> "ProphetModel":
        """Fit the Prophet model.

        Prophet requires a DataFrame with columns `ds` (date) and `y`
        (target). Extra regressors are passed as additional columns,
        registered via `add_regressor`.
        """
        df = pd.DataFrame({"ds": pd.to_datetime(dates), "y": np.asarray(y, dtype=float)})
        if exog is not None and self.regressor_cols:
            for col in self.regressor_cols:
                if col not in exog.columns:
                    raise ValueError(f"Regressor column '{col}' missing from exog.")
                df[col] = exog[col].to_numpy()

        self.model_ = self._Prophet(
            daily_seasonality=self.daily_seasonality,
            weekly_seasonality=self.weekly_seasonality,
            yearly_seasonality=self.yearly_seasonality,
            holidays=self.holidays,
        )
        for col in self.regressor_cols:
            self.model_.add_regressor(col)

        self.model_.fit(df)
        self.last_date_ = df["ds"].max()
        return self

    def predict(
        self,
        horizon: int,
        future_dates: pd.Series | None = None,
        exog_future: pd.DataFrame | None = None,
    ) -> np.ndarray:
        """Forecast `horizon` future days.

        If `future_dates` is None, generates consecutive daily dates
        starting the day after `last_date_`. If the model uses extra
        regressors, `exog_future` must provide their future values.
        """
        if self.model_ is None:
            raise RuntimeError("Call fit() before predict().")

        if future_dates is None:
            future_dates = pd.date_range(
                start=self.last_date_ + pd.Timedelta(days=1),
                periods=horizon,
                freq="D",
            )

        fut = pd.DataFrame({"ds": pd.to_datetime(future_dates)})
        if self.regressor_cols:
            if exog_future is None:
                raise ValueError("Model uses regressors — provide exog_future.")
            for col in self.regressor_cols:
                if col not in exog_future.columns:
                    raise ValueError(f"exog_future missing column '{col}'.")
                fut[col] = exog_future[col].to_numpy()[:horizon]

        forecast = self.model_.predict(fut)
        return forecast["yhat"].to_numpy()

    def __repr__(self) -> str:
        state = "fitted" if self.model_ is not None else "unfitted"
        return f"ProphetModel({state}, regressors={self.regressor_cols})"


def german_holidays_frame(years: list[int]) -> pd.DataFrame:
    """Minimal German public-holidays frame in Prophet-compatible format.

    Covers the fixed-date holidays relevant to Rossmann's timeframe.
    Good enough for Baden-Württemberg / Bayern majority of stores;
    the StateHoliday exogenous flag captures any residual variation.
    """
    fixed = [
        ("New Year",  "01-01"),
        ("Labour Day", "05-01"),
        ("German Unity", "10-03"),
        ("Christmas Day", "12-25"),
        ("Boxing Day", "12-26"),
    ]
    rows = []
    for y in years:
        for name, md in fixed:
            rows.append({"holiday": name, "ds": pd.Timestamp(f"{y}-{md}")})
    return pd.DataFrame(rows)
