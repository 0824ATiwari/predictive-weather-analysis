"""Live weather integration via the OpenWeatherMap API.

The API key is read from the ``OPENWEATHER_API_KEY`` environment variable (or
passed explicitly). All network calls degrade gracefully: when no key is
configured or the request fails, ``None`` is returned so the dashboard can fall
back to the bundled historical CSV.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import pandas as pd
import requests

CURRENT_URL = "https://api.openweathermap.org/data/2.5/weather"
FORECAST_URL = "https://api.openweathermap.org/data/2.5/forecast"
TIMEOUT = 10


def get_api_key(explicit: str | None = None) -> str | None:
    """Resolve the API key from the argument or environment."""
    return explicit or os.environ.get("OPENWEATHER_API_KEY") or None


def is_configured(explicit: str | None = None) -> bool:
    return bool(get_api_key(explicit))


@dataclass
class CurrentWeather:
    city: str
    meantemp: float
    humidity: float
    wind_speed: float
    meanpressure: float
    description: str
    observed_at: pd.Timestamp


def fetch_current(
    lat: float, lon: float, city: str = "", api_key: str | None = None
) -> CurrentWeather | None:
    """Fetch current conditions for a coordinate. Returns ``None`` on failure."""
    key = get_api_key(api_key)
    if not key:
        return None
    try:
        resp = requests.get(
            CURRENT_URL,
            params={"lat": lat, "lon": lon, "appid": key, "units": "metric"},
            timeout=TIMEOUT,
        )
        resp.raise_for_status()
        data = resp.json()
    except (requests.RequestException, ValueError):
        return None

    return _parse_current(data, city)


def _parse_current(data: dict, city: str) -> CurrentWeather:
    main = data.get("main", {})
    wind = data.get("wind", {})
    weather = data.get("weather", [{}])
    return CurrentWeather(
        city=city or data.get("name", ""),
        meantemp=float(main.get("temp", float("nan"))),
        humidity=float(main.get("humidity", float("nan"))),
        # API returns m/s; convert to km/h to match the historical dataset.
        wind_speed=float(wind.get("speed", 0.0)) * 3.6,
        meanpressure=float(main.get("pressure", float("nan"))),
        description=str(weather[0].get("description", "")).title(),
        observed_at=pd.to_datetime(data.get("dt", 0), unit="s"),
    )


def fetch_forecast(
    lat: float, lon: float, api_key: str | None = None
) -> pd.DataFrame | None:
    """Fetch the free 5-day / 3-hour forecast aggregated to daily means."""
    key = get_api_key(api_key)
    if not key:
        return None
    try:
        resp = requests.get(
            FORECAST_URL,
            params={"lat": lat, "lon": lon, "appid": key, "units": "metric"},
            timeout=TIMEOUT,
        )
        resp.raise_for_status()
        data = resp.json()
    except (requests.RequestException, ValueError):
        return None

    return _parse_forecast(data)


def _parse_forecast(data: dict) -> pd.DataFrame:
    rows = []
    for item in data.get("list", []):
        main = item.get("main", {})
        wind = item.get("wind", {})
        rows.append(
            {
                "date": pd.to_datetime(item.get("dt", 0), unit="s"),
                "meantemp": main.get("temp"),
                "humidity": main.get("humidity"),
                "wind_speed": float(wind.get("speed", 0.0)) * 3.6,
                "meanpressure": main.get("pressure"),
            }
        )
    if not rows:
        return pd.DataFrame(columns=["date", "meantemp", "humidity", "wind_speed", "meanpressure"])

    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    daily = df.groupby("date", as_index=False).mean(numeric_only=True)
    return daily
