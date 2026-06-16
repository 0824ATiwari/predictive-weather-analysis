import pandas as pd

from src.data_loader import (
    clean_weather_df,
    list_cities,
    load_test_data,
    load_training_data,
)


def test_clean_weather_df_normalises_columns_and_types():
    raw = pd.DataFrame(
        {
            " Date ": ["2020-01-02", "2020-01-01", "2020-01-01"],
            "MeanTemp": [20.0, 18.0, 18.0],
            "Humidity": [50, 60, 60],
            "Wind Speed": [5, 4, 4],
            "MeanPressure": [1010, 1012, 1012],
        }
    )
    out = clean_weather_df(raw)
    assert list(out.columns[:1]) == ["date"]
    assert "wind_speed" in out.columns
    assert pd.api.types.is_datetime64_any_dtype(out["date"])
    # duplicate date dropped and sorted ascending
    assert len(out) == 2
    assert out["date"].is_monotonic_increasing


def test_clean_weather_df_drops_bad_pressure():
    raw = pd.DataFrame(
        {
            "date": ["2020-01-01", "2020-01-02", "2020-01-03"],
            "meantemp": [15.0, 16.0, 17.0],
            "humidity": [80, 81, 82],
            "wind_speed": [2, 3, 4],
            "meanpressure": [59.0, 1015.0, 7600.0],
        }
    )
    out = clean_weather_df(raw)
    # impossible 59 and 7600 hPa are repaired by fill, never left as-is
    assert out["meanpressure"].between(870, 1090).all()


def test_load_training_and_test_data():
    train = load_training_data("Delhi")
    test = load_test_data("Delhi")
    assert not train.empty
    assert test is not None and not test.empty
    for col in ["date", "meantemp", "humidity", "wind_speed", "meanpressure"]:
        assert col in train.columns
    # held-out test pressure must be cleaned to a sane range
    assert test["meanpressure"].between(870, 1090).all()


def test_list_cities_contains_delhi():
    assert "Delhi" in list_cities()
