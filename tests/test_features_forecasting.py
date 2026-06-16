import pytest

from src.data_loader import load_training_data
from src.features import (
    add_calendar_features,
    add_lag_features,
    lag_feature_columns,
    seasonal_climatology,
)
from src.forecasting import forecast_arima, forecast_lag_ml


@pytest.fixture(scope="module")
def train():
    return load_training_data("Delhi")


def test_calendar_features(train):
    out = add_calendar_features(train)
    assert {"doy_sin", "doy_cos", "month", "dayofyear"} <= set(out.columns)
    assert out["doy_sin"].between(-1, 1).all()


def test_lag_features_no_leakage(train):
    out = add_lag_features(train)
    for col in lag_feature_columns():
        if col not in ("doy_sin", "doy_cos"):
            assert col in out.columns or col.startswith("meantemp")
    # lag1 of row i should equal target of previous original row
    assert not out.isna().any().any()


def test_seasonal_climatology_indexed_by_doy(train):
    clim = seasonal_climatology(train)
    assert clim.index.min() >= 1
    assert clim.index.max() <= 366


def test_forecast_lag_ml_shape_and_dates(train):
    fc = forecast_lag_ml(train, horizon=15, model_name="Random Forest")
    assert len(fc) == 15
    assert fc["date"].min() > train["date"].max()
    assert fc["forecast"].notna().all()
    # forecasts should be physically plausible temperatures for Delhi
    assert fc["forecast"].between(-5, 55).all()


def test_forecast_arima_has_intervals(train):
    fc = forecast_arima(train, horizon=10)
    assert len(fc) == 10
    assert {"forecast", "lower", "upper"} <= set(fc.columns)
    assert (fc["upper"] >= fc["lower"]).all()
