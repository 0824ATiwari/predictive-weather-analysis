"""True time-series forecasting of future, unseen dates.

Two approaches are provided:

* :func:`forecast_lag_ml` — an autoregressive ML forecaster that uses lag /
  rolling features and predicts one day at a time, feeding each prediction back
  in (recursive multi-step forecasting).
* :func:`forecast_arima` — a classic ARIMA model from ``statsmodels``.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from .features import (
    add_calendar_features,
    add_lag_features,
    lag_feature_columns,
)
from .models import build_model


def forecast_lag_ml(
    df: pd.DataFrame,
    horizon: int = 30,
    target: str = "meantemp",
    model_name: str = "Random Forest",
) -> pd.DataFrame:
    """Recursive multi-step forecast using lag/rolling features.

    Returns a dataframe with ``date`` and ``forecast`` columns for the next
    ``horizon`` days after the last observed date.
    """
    history = df.sort_values("date").copy()
    feat_cols = lag_feature_columns(target=target)

    supervised = add_lag_features(add_calendar_features(history), target=target)
    model = build_model(model_name)
    model.fit(supervised[feat_cols], supervised[target])

    # Rolling buffer of the most recent target values (newest last).
    series = history[[target]].copy()
    series["date"] = history["date"].values
    last_date = history["date"].max()

    preds = []
    for step in range(1, horizon + 1):
        next_date = last_date + pd.Timedelta(days=step)
        row = _build_feature_row(series, next_date, target)
        yhat = float(model.predict(row[feat_cols])[0])
        preds.append({"date": next_date, "forecast": yhat})
        series = pd.concat(
            [series, pd.DataFrame([{target: yhat, "date": next_date}])],
            ignore_index=True,
        )

    return pd.DataFrame(preds)


def _build_feature_row(series: pd.DataFrame, next_date, target: str) -> pd.DataFrame:
    """Construct a one-row feature frame for ``next_date`` from history."""
    vals = series[target].to_numpy()
    doy = next_date.dayofyear
    row = {
        "doy_sin": np.sin(2 * np.pi * doy / 365.25),
        "doy_cos": np.cos(2 * np.pi * doy / 365.25),
    }
    for lag in (1, 2, 3, 7):
        row[f"{target}_lag{lag}"] = vals[-lag]
    for win in (3, 7, 14):
        window = vals[-win:]
        row[f"{target}_rollmean{win}"] = float(np.mean(window))
        row[f"{target}_rollstd{win}"] = float(np.std(window, ddof=1)) if len(window) > 1 else 0.0
    return pd.DataFrame([row])


def forecast_arima(
    df: pd.DataFrame,
    horizon: int = 30,
    target: str = "meantemp",
    order: tuple[int, int, int] = (5, 1, 2),
) -> pd.DataFrame:
    """ARIMA forecast of the next ``horizon`` days.

    Falls back to a seasonal-naive style mean if the fit fails.
    """
    from statsmodels.tsa.arima.model import ARIMA

    history = df.sort_values("date").copy()
    series = pd.Series(
        history[target].to_numpy(),
        index=pd.DatetimeIndex(history["date"]).to_period("D"),
    )
    last_date = history["date"].max()
    future_dates = pd.date_range(last_date + pd.Timedelta(days=1), periods=horizon)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            fit = ARIMA(series, order=order).fit()
            fc = fit.get_forecast(steps=horizon)
            mean = np.asarray(fc.predicted_mean)
            ci = fc.conf_int(alpha=0.2)
            lower = np.asarray(ci.iloc[:, 0])
            upper = np.asarray(ci.iloc[:, 1])
        except Exception:
            mean = np.repeat(history[target].tail(7).mean(), horizon)
            lower = mean - 2.0
            upper = mean + 2.0

    return pd.DataFrame(
        {"date": future_dates, "forecast": mean, "lower": lower, "upper": upper}
    )


def backtest_forecast(
    df: pd.DataFrame,
    horizon: int = 30,
    target: str = "meantemp",
    model_name: str = "Random Forest",
) -> dict[str, float]:
    """Hold out the last ``horizon`` days and measure forecast MAE."""
    from sklearn.metrics import mean_absolute_error, r2_score

    history = df.sort_values("date").copy()
    if len(history) <= horizon + 30:
        return {"mae": float("nan"), "r2": float("nan")}

    train = history.iloc[:-horizon]
    actual = history.iloc[-horizon:][target].to_numpy()
    fc = forecast_lag_ml(train, horizon=horizon, target=target, model_name=model_name)
    pred = fc["forecast"].to_numpy()[: len(actual)]
    return {
        "mae": float(mean_absolute_error(actual, pred)),
        "r2": float(r2_score(actual, pred)),
    }
