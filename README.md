# Predictive Weather Analytics

An AI-driven weather monitoring **and forecasting** dashboard built with
Streamlit. It started as a single same-day Linear Regression and has been
rebuilt into a full analytics suite: genuine out-of-sample validation, model
comparison, true time-series forecasting, live weather, multi-city support,
rich diagnostics, anomaly detection, exportable reports and a Docker deployment.

## Features

| # | Feature | Where |
|---|---------|-------|
| 1 | **Held-out validation** against `DailyDelhiClimateTest.csv` for genuine out-of-sample MAE/R² | `src/models.py` → `evaluate_holdout`, "Model Comparison" tab |
| 2 | **Model comparison** — Linear, Ridge, Lasso, Random Forest, Gradient Boosting with side-by-side MAE/R² | `src/models.py` → `compare_models`, "Model Comparison" tab |
| 3 | **True time-series forecasting** of future unseen dates via lag/rolling features (recursive ML) and ARIMA | `src/features.py`, `src/forecasting.py`, "Forecast" tab |
| 4 | **Live weather API** (OpenWeatherMap) for real-time conditions + 5-day forecast | `src/live_weather.py`, "Live Weather" tab |
| 5 | **Multi-city** support via a parameterised data loader + sidebar selector | `src/data_loader.py` |
| 6 | **Model diagnostics** — R², residual distribution, residuals-vs-fitted, coefficients / feature importances | "Diagnostics" tab |
| 7 | **Anomaly / extreme-weather detection** vs seasonal norms (z-score) | `src/anomaly.py`, "Anomalies" tab |
| 8 | **Docker** + Streamlit Cloud deploy and **automated tests** | `Dockerfile`, `docker-compose.yml`, `tests/`, `.github/workflows/ci.yml` |
| 9 | **Downloadable reports** — filtered data (CSV), model comparison (CSV), full summary (PDF) | `src/reports.py`, "Reports" tab |

## Project layout

```
app.py                  # Streamlit dashboard (tabbed UI)
src/
  data_loader.py        # cleaning + multi-city registry
  features.py           # lag / rolling / calendar / seasonal features
  models.py             # model registry, internal + held-out evaluation
  forecasting.py        # recursive lag-ML and ARIMA forecasters
  live_weather.py       # OpenWeatherMap client (graceful fallback)
  anomaly.py            # seasonal-norm anomaly detection
  reports.py            # CSV / PDF export
tests/                  # pytest suite for cleaning, models, forecasting, etc.
Dockerfile, docker-compose.yml
```

## Quickstart (local)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Open http://localhost:8501.

## Live weather (optional)

The live tab uses the already-declared `requests` dependency to call
OpenWeatherMap. Provide a key either way:

```bash
export OPENWEATHER_API_KEY="your_key_here"   # or paste it in the sidebar
```

Get a free key at https://openweathermap.org/api. Without a key the rest of the
dashboard works fully against the bundled historical CSVs.

## Docker

```bash
docker compose up --build
# or
docker build -t predictive-weather-analysis .
docker run -p 8501:8501 -e OPENWEATHER_API_KEY=$OPENWEATHER_API_KEY predictive-weather-analysis
```

## Deploy to Streamlit Community Cloud

1. Push this repo to GitHub.
2. On https://share.streamlit.io create a new app pointing at `app.py`.
3. Add `OPENWEATHER_API_KEY` under *App → Settings → Secrets* (optional).

## Tests & lint

```bash
pip install -r requirements-dev.txt
ruff check app.py src tests
pytest -q
```

CI runs both on every push / PR via `.github/workflows/ci.yml`.

## Data

Bundled historical data is the [Daily Delhi Climate](https://www.kaggle.com/datasets/sumanthvrao/daily-climate-time-series-data)
dataset (`DailyDelhiClimateTrain.csv` / `DailyDelhiClimateTest.csv`). Other
cities in the selector are served live through the API.
