"""Seasonal-naive baseline for retail forecasting.

The forecast for day T is simply the observed sales from day T - season_length.
With weekly retail data, `season_length=7` captures day-of-week patterns.

Despite its simplicity, seasonal naive is often *hard* to beat on short
horizons in highly-seasonal retail data — a model that cannot outperform
it is not useful. It therefore serves as the ground floor in all
comparisons.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


class SeasonalNaive:
    """Forecast y_t = y_{t - season_length}.

    Parameters
    ----------
    season_length : int, default 7
        Length of the seasonal cycle (7 = weekly).
    """

    def __init__(self, season_length: int = 7) -> None:
        self.season_length = season_length
        self._history: np.ndarray | None = None

    def fit(self, y: pd.Series | np.ndarray) -> "SeasonalNaive":
        """Store the last `season_length` observations for forecasting."""
        arr = np.asarray(y, dtype=float)
        if len(arr) < self.season_length:
            raise ValueError(
                f"Need at least {self.season_length} observations to fit "
                f"seasonal naive, got {len(arr)}."
            )
        self._history = arr
        return self

    def predict(self, horizon: int) -> np.ndarray:
        """Return `horizon` future forecasts.

        The recipe: for each future step i (1-indexed), the forecast is
        the value `season_length` steps before i, cycling through the
        last-known season.
        """
        if self._history is None:
            raise RuntimeError("Call fit() before predict().")

        last_season = self._history[-self.season_length:]
        preds = np.empty(horizon)
        for i in range(horizon):
            preds[i] = last_season[i % self.season_length]
        return preds

    def __repr__(self) -> str:
        return f"SeasonalNaive(season_length={self.season_length})"
