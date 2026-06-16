"""Time-series feature engineering: lags, rolling stats and seasonal terms."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data_loader import FEATURE_COLUMNS


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add cyclical day-of-year / month features used by the ML models."""
    df = df.copy()
    doy = df["date"].dt.dayofyear
    df["dayofyear"] = doy
    df["month"] = df["date"].dt.month
    df["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    return df


def add_lag_features(
    df: pd.DataFrame,
    target: str = "meantemp",
    lags: tuple[int, ...] = (1, 2, 3, 7),
    rolling_windows: tuple[int, ...] = (3, 7, 14),
) -> pd.DataFrame:
    """Append lagged values and rolling means/stds of ``target``.

    Rows that lack enough history (the first ``max(lag, window)`` rows) are
    dropped so the resulting frame is ready for supervised learning.
    """
    df = df.sort_values("date").copy()

    for lag in lags:
        df[f"{target}_lag{lag}"] = df[target].shift(lag)

    for win in rolling_windows:
        # ``shift(1)`` keeps the window strictly in the past (no leakage).
        df[f"{target}_rollmean{win}"] = df[target].shift(1).rolling(win).mean()
        df[f"{target}_rollstd{win}"] = df[target].shift(1).rolling(win).std()

    return df.dropna().reset_index(drop=True)


def lag_feature_columns(
    target: str = "meantemp",
    lags: tuple[int, ...] = (1, 2, 3, 7),
    rolling_windows: tuple[int, ...] = (3, 7, 14),
) -> list[str]:
    """Names of the engineered columns produced by :func:`add_lag_features`."""
    cols = [f"{target}_lag{lag}" for lag in lags]
    for win in rolling_windows:
        cols += [f"{target}_rollmean{win}", f"{target}_rollstd{win}"]
    cols += ["doy_sin", "doy_cos"]
    return cols


def build_supervised_frame(
    df: pd.DataFrame, target: str = "meantemp"
) -> pd.DataFrame:
    """Convenience: calendar + lag features in one call."""
    return add_lag_features(add_calendar_features(df), target=target)


def seasonal_climatology(df: pd.DataFrame, column: str = "meantemp") -> pd.Series:
    """Mean value of ``column`` for each day-of-year (the seasonal norm)."""
    doy = df["date"].dt.dayofyear
    return df.groupby(doy)[column].mean()


__all__ = [
    "FEATURE_COLUMNS",
    "add_calendar_features",
    "add_lag_features",
    "lag_feature_columns",
    "build_supervised_frame",
    "seasonal_climatology",
]
