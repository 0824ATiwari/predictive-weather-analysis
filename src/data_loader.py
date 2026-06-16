"""Data loading and cleaning utilities.

The loader is parameterised by *city* so the dashboard can support multiple
locations. Delhi ships with the historical Kaggle dataset
(``DailyDelhiClimateTrain.csv`` / ``DailyDelhiClimateTest.csv``); other cities
are served live via the weather API (see :mod:`src.live_weather`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

# Repository root (this file lives in ``<root>/src``).
ROOT = Path(__file__).resolve().parents[1]

FEATURE_COLUMNS = ["meantemp", "humidity", "wind_speed", "meanpressure"]


@dataclass(frozen=True)
class City:
    """Metadata describing a selectable city."""

    name: str
    latitude: float
    longitude: float
    train_csv: str | None = None
    test_csv: str | None = None
    country: str = ""
    aliases: tuple[str, ...] = field(default_factory=tuple)

    @property
    def has_history(self) -> bool:
        return self.train_csv is not None


# Registry of supported cities. Delhi is backed by the bundled CSV history;
# the others are available through the live API only.
CITY_REGISTRY: dict[str, City] = {
    "Delhi": City(
        name="Delhi",
        latitude=28.6139,
        longitude=77.2090,
        train_csv="DailyDelhiClimateTrain.csv",
        test_csv="DailyDelhiClimateTest.csv",
        country="IN",
    ),
    "Mumbai": City(name="Mumbai", latitude=19.0760, longitude=72.8777, country="IN"),
    "Bengaluru": City(name="Bengaluru", latitude=12.9716, longitude=77.5946, country="IN"),
    "Chennai": City(name="Chennai", latitude=13.0827, longitude=80.2707, country="IN"),
    "Kolkata": City(name="Kolkata", latitude=22.5726, longitude=88.3639, country="IN"),
    "London": City(name="London", latitude=51.5072, longitude=-0.1276, country="GB"),
    "New York": City(name="New York", latitude=40.7128, longitude=-74.0060, country="US"),
}


def list_cities() -> list[str]:
    """Return the list of selectable city names."""
    return list(CITY_REGISTRY)


def get_city(name: str) -> City:
    """Look up a :class:`City` by name (raises ``KeyError`` if unknown)."""
    return CITY_REGISTRY[name]


def clean_weather_df(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise columns and clean a raw weather dataframe.

    - lower/strip/snake_case column names
    - parse the ``date`` column to ``datetime`` and sort ascending
    - drop duplicate dates and fully empty rows
    - coerce numeric columns and forward/back-fill small gaps
    - drop physically impossible pressure readings (sensor glitches)
    """
    df = df.copy()
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df = df.dropna(subset=["date"]).sort_values("date")
        df = df.drop_duplicates(subset=["date"], keep="first")

    for col in FEATURE_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # The Delhi test set contains a handful of corrupt pressure values
    # (e.g. ~59 hPa or ~7600 hPa). Treat anything outside a sane range as NaN.
    if "meanpressure" in df.columns:
        bad = (df["meanpressure"] < 870) | (df["meanpressure"] > 1090)
        df.loc[bad, "meanpressure"] = pd.NA
        df["meanpressure"] = pd.to_numeric(df["meanpressure"], errors="coerce")

    present = [c for c in FEATURE_COLUMNS if c in df.columns]
    if present:
        df[present] = df[present].ffill().bfill()
        df = df.dropna(subset=present, how="all")

    return df.reset_index(drop=True)


def _resolve(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def load_csv(path: str) -> pd.DataFrame:
    """Load and clean a single weather CSV."""
    return clean_weather_df(pd.read_csv(_resolve(path)))


def load_training_data(city: str = "Delhi") -> pd.DataFrame:
    """Load the cleaned historical (training) dataset for a city."""
    c = get_city(city)
    if not c.train_csv:
        raise ValueError(f"No bundled history for {city}; use the live API instead.")
    return load_csv(c.train_csv)


def load_test_data(city: str = "Delhi") -> pd.DataFrame | None:
    """Load the cleaned held-out (test) dataset for a city, if available."""
    c = get_city(city)
    if not c.test_csv:
        return None
    return load_csv(c.test_csv)
