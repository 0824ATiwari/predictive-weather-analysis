import pandas as pd

from src.anomaly import anomaly_summary, detect_anomalies
from src.data_loader import load_training_data
from src.live_weather import _parse_current, _parse_forecast, is_configured
from src.reports import build_pdf_report, dataframe_to_csv_bytes


def test_detect_anomalies_columns_and_summary():
    df = load_training_data("Delhi")
    flagged = detect_anomalies(df, column="meantemp", z_threshold=2.0)
    for col in ["seasonal_norm", "deviation", "zscore", "is_anomaly", "anomaly_type"]:
        assert col in flagged.columns
    summ = anomaly_summary(flagged)
    assert summ["total"] == summ["high"] + summ["low"]
    assert summ["total"] > 0  # Delhi has known extreme days


def test_anomaly_threshold_monotonic():
    df = load_training_data("Delhi")
    loose = anomaly_summary(detect_anomalies(df, z_threshold=1.5))["total"]
    strict = anomaly_summary(detect_anomalies(df, z_threshold=3.0))["total"]
    assert loose >= strict


def test_csv_bytes_roundtrip():
    df = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
    raw = dataframe_to_csv_bytes(df)
    assert isinstance(raw, bytes)
    assert b"a,b" in raw


def test_pdf_report_is_valid_pdf():
    pdf = build_pdf_report(
        title="Report",
        city="Delhi",
        summary={"Avg Temp": "25.0 °C"},
        model_table=pd.DataFrame([{"Model": "Ridge", "MAE": 2.3, "R²": 0.78}]),
        anomaly_summary={"total": 5, "high": 3, "low": 2},
        date_range=("2013-01-01", "2017-01-01"),
    )
    assert pdf.startswith(b"%PDF")
    assert len(pdf) > 1000


def test_live_weather_not_configured_without_key(monkeypatch):
    monkeypatch.delenv("OPENWEATHER_API_KEY", raising=False)
    assert is_configured() is False


def test_parse_current_converts_wind_to_kmh():
    data = {
        "name": "Delhi",
        "dt": 1700000000,
        "main": {"temp": 30.0, "humidity": 40, "pressure": 1008},
        "wind": {"speed": 10.0},  # m/s
        "weather": [{"description": "clear sky"}],
    }
    cw = _parse_current(data, "Delhi")
    assert cw.meantemp == 30.0
    assert abs(cw.wind_speed - 36.0) < 1e-6  # 10 m/s -> 36 km/h
    assert cw.description == "Clear Sky"


def test_parse_forecast_aggregates_daily():
    data = {
        "list": [
            {"dt": 1700000000, "main": {"temp": 20, "humidity": 50, "pressure": 1010}, "wind": {"speed": 2}},
            {"dt": 1700010800, "main": {"temp": 24, "humidity": 45, "pressure": 1009}, "wind": {"speed": 3}},
        ]
    }
    df = _parse_forecast(data)
    assert "date" in df.columns
    assert df["meantemp"].notna().all()
