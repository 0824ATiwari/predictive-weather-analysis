"""AI-Driven Hyper-Local Weather Monitoring & Forecasting Dashboard.

A Streamlit app that goes well beyond a single same-day linear regression:

* genuine out-of-sample validation against the held-out test CSV
* side-by-side comparison of several regression models
* true multi-step time-series forecasting (lag-feature ML + ARIMA)
* live weather via the OpenWeatherMap API (optional)
* multi-city selection
* rich diagnostics (R², residuals, coefficients / feature importances)
* anomaly / extreme-weather detection against seasonal norms
* downloadable CSV / PDF reports
"""

from __future__ import annotations

import os

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.anomaly import anomaly_summary, detect_anomalies
from src.data_loader import (
    FEATURE_COLUMNS,
    get_city,
    list_cities,
    load_test_data,
    load_training_data,
)
from src.forecasting import backtest_forecast, forecast_arima, forecast_lag_ml
from src.live_weather import fetch_current, fetch_forecast, is_configured
from src.models import (
    AVAILABLE_MODELS,
    DEFAULT_FEATURES,
    DEFAULT_TARGET,
    compare_models,
)
from src.reports import build_pdf_report, dataframe_to_csv_bytes

# ── Page Config ──────────────────────────────────────────────
st.set_page_config(
    page_title="AI Weather Monitoring Dashboard",
    page_icon="🌤️",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(
    "<style>#MainMenu {visibility: hidden;} footer {visibility: hidden;}</style>",
    unsafe_allow_html=True,
)

PRETTY = {
    "meantemp": "Mean Temperature (°C)",
    "humidity": "Humidity (%)",
    "wind_speed": "Wind Speed (km/h)",
    "meanpressure": "Pressure (hPa)",
}


# ── Cached data / model helpers ──────────────────────────────
@st.cache_data(show_spinner=False)
def _load_train(city: str) -> pd.DataFrame:
    return load_training_data(city)


@st.cache_data(show_spinner=False)
def _load_test(city: str):
    return load_test_data(city)


@st.cache_data(show_spinner=False)
def _compare(city: str, use_holdout: bool):
    train = _load_train(city)
    test = _load_test(city) if use_holdout else None
    return compare_models(train, test)


@st.cache_data(show_spinner=False)
def _detect(city: str, column: str, threshold: float):
    return detect_anomalies(_load_train(city), column=column, z_threshold=threshold)


@st.cache_data(show_spinner=True)
def _forecast_lag(city: str, horizon: int, model_name: str):
    return forecast_lag_ml(_load_train(city), horizon=horizon, model_name=model_name)


@st.cache_data(show_spinner=True)
def _forecast_arima(city: str, horizon: int):
    return forecast_arima(_load_train(city), horizon=horizon)


@st.cache_data(show_spinner=True)
def _backtest(city: str, horizon: int, model_name: str):
    return backtest_forecast(_load_train(city), horizon=horizon, model_name=model_name)


def render_live(city_meta, api_key):
    """Render the live weather section (shared by all cities)."""
    st.subheader("🛰️ Live Weather (OpenWeatherMap)")
    if not is_configured(api_key):
        st.warning(
            "No API key configured. Enter an OpenWeatherMap key in the sidebar "
            "or set the `OPENWEATHER_API_KEY` environment variable to enable "
            "live data. The rest of the dashboard works without it."
        )
        return

    current = fetch_current(city_meta.latitude, city_meta.longitude, city_meta.name, api_key)
    if current is None:
        st.error("Could not fetch live data (check the API key or network).")
        return

    st.markdown(f"**{current.description}** — observed {current.observed_at:%Y-%m-%d %H:%M UTC}")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("🌡️ Temp", f"{current.meantemp:.1f} °C")
    c2.metric("💧 Humidity", f"{current.humidity:.0f} %")
    c3.metric("💨 Wind", f"{current.wind_speed:.1f} km/h")
    c4.metric("🔵 Pressure", f"{current.meanpressure:.0f} hPa")

    fc = fetch_forecast(city_meta.latitude, city_meta.longitude, api_key)
    if fc is not None and not fc.empty:
        st.markdown("**5-day forecast (daily mean)**")
        st.plotly_chart(
            px.line(fc, x="date", y="meantemp", markers=True, title="Forecast Temperature (°C)",
                    color_discrete_sequence=["#00b4d8"]),
            use_container_width=True,
        )
        with st.expander("📋 Forecast detail"):
            st.dataframe(fc, use_container_width=True, hide_index=True)


# ── Sidebar ──────────────────────────────────────────────────
st.sidebar.title("🌦️ Weather AI")
st.sidebar.caption("Hyper-local monitoring & forecasting")

city = st.sidebar.selectbox("🏙️ City", list_cities(), index=0)
city_meta = get_city(city)

api_key_input = st.sidebar.text_input(
    "OpenWeatherMap API key (optional)",
    value="",
    type="password",
    help="Leave blank to read OPENWEATHER_API_KEY from the environment.",
)
api_key = api_key_input or os.environ.get("OPENWEATHER_API_KEY") or None

if not city_meta.has_history:
    st.sidebar.info(
        f"No bundled history for **{city}**. Use the **Live Weather** tab "
        "(requires an API key)."
    )

st.title("🌦️ AI-Driven Hyper-Local Weather Monitoring System")
st.markdown(f"**Interactive weather analytics & forecasting | {city}**")
st.divider()

if not city_meta.has_history:
    st.warning(
        f"Historical data is only bundled for Delhi. For **{city}**, switch to "
        "the **Live Weather** tab below to fetch real-time conditions and a "
        "5-day forecast from OpenWeatherMap."
    )
    _live_only = True
else:
    _live_only = False

if not _live_only:
    df = _load_train(city)
    test_df = _load_test(city)

    # Sidebar filters that depend on the loaded data.
    start_date = st.sidebar.date_input("Start Date", df["date"].min())
    end_date = st.sidebar.date_input("End Date", df["date"].max())
    parameter = st.sidebar.selectbox("Parameter", FEATURE_COLUMNS)
    st.sidebar.divider()
    model_choice = st.sidebar.selectbox("🤖 Model", AVAILABLE_MODELS, index=0)
    use_holdout = st.sidebar.checkbox(
        "Validate on held-out test CSV",
        value=test_df is not None,
        disabled=test_df is None,
        help="Train on the full training set and score on DailyDelhiClimateTest.csv.",
    )
    horizon = st.sidebar.slider("Forecast horizon (days)", 7, 90, 30, step=1)
    anomaly_threshold = st.sidebar.slider("Anomaly z-score threshold", 1.0, 4.0, 2.0, 0.1)

    mask = (df["date"] >= pd.Timestamp(start_date)) & (df["date"] <= pd.Timestamp(end_date))
    filtered_df = df[mask]

    table, results = _compare(city, use_holdout and test_df is not None)

    tab_overview, tab_models, tab_diag, tab_forecast, tab_anom, tab_live, tab_report = st.tabs(
        [
            "📊 Overview",
            "🤖 Model Comparison",
            "🔬 Diagnostics",
            "🔮 Forecast",
            "🚨 Anomalies",
            "🛰️ Live Weather",
            "📑 Reports",
        ]
    )

    # ── Overview ─────────────────────────────────────────────
    with tab_overview:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("🌡️ Avg Temp", f"{filtered_df['meantemp'].mean():.1f} °C")
        c2.metric("💧 Avg Humidity", f"{filtered_df['humidity'].mean():.1f} %")
        c3.metric("💨 Avg Wind", f"{filtered_df['wind_speed'].mean():.1f} km/h")
        c4.metric("🔵 Avg Pressure", f"{filtered_df['meanpressure'].mean():.1f} hPa")
        st.divider()

        st.subheader(f"📈 {PRETTY[parameter]} Over Time")
        fig_line = px.line(
            filtered_df, x="date", y=parameter, color_discrete_sequence=["#00b4d8"]
        )
        fig_line.update_layout(hovermode="x unified", xaxis_title="Date", yaxis_title=PRETTY[parameter])
        st.plotly_chart(fig_line, use_container_width=True)

        st.subheader("📊 All Parameters")
        ca, cb = st.columns(2)
        with ca:
            st.plotly_chart(
                px.line(filtered_df, x="date", y="meantemp", title="Temperature (°C)",
                        color_discrete_sequence=["#e63946"]),
                use_container_width=True,
            )
            st.plotly_chart(
                px.line(filtered_df, x="date", y="wind_speed", title="Wind Speed (km/h)",
                        color_discrete_sequence=["#2a9d8f"]),
                use_container_width=True,
            )
        with cb:
            st.plotly_chart(
                px.line(filtered_df, x="date", y="humidity", title="Humidity (%)",
                        color_discrete_sequence=["#457b9d"]),
                use_container_width=True,
            )
            st.plotly_chart(
                px.line(filtered_df, x="date", y="meanpressure", title="Pressure (hPa)",
                        color_discrete_sequence=["#f4a261"]),
                use_container_width=True,
            )

        st.subheader("🔥 Correlation Heatmap")
        corr = filtered_df[FEATURE_COLUMNS].corr()
        fig_heat = go.Figure(
            data=go.Heatmap(
                z=corr.values, x=corr.columns, y=corr.columns, colorscale="RdBu",
                zmin=-1, zmax=1, text=corr.values.round(2), texttemplate="%{text}",
            )
        )
        st.plotly_chart(fig_heat, use_container_width=True)

        with st.expander("📋 View Raw Data"):
            st.dataframe(filtered_df, use_container_width=True)

    # ── Model Comparison ─────────────────────────────────────
    with tab_models:
        eval_kind = "out-of-sample (held-out test CSV)" if (use_holdout and test_df is not None) else "internal 80/20 split"
        st.subheader("🤖 Model Comparison")
        st.caption(f"Evaluation: **{eval_kind}**. Lower MAE / higher R² is better.")

        styled = table.copy()
        styled["MAE"] = styled["MAE"].round(3)
        styled["R²"] = styled["R²"].round(3)
        st.dataframe(styled, use_container_width=True, hide_index=True)

        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(
                px.bar(table, x="Model", y="MAE", color="MAE", color_continuous_scale="Blues_r",
                       title="MAE by Model"),
                use_container_width=True,
            )
        with c2:
            st.plotly_chart(
                px.bar(table, x="Model", y="R²", color="R²", color_continuous_scale="Greens",
                       title="R² by Model"),
                use_container_width=True,
            )

        st.divider()
        st.subheader(f"🔮 Actual vs Predicted — {model_choice}")
        res = results[model_choice]
        col_a, col_b = st.columns([2, 1])
        with col_a:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=res.y_true, y=res.y_pred, mode="markers",
                                     marker=dict(color="#00b4d8", opacity=0.6, size=5), name="Predictions"))
            lo, hi = min(res.y_true.min(), res.y_pred.min()), max(res.y_true.max(), res.y_pred.max())
            fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines",
                                     line=dict(color="#e63946", dash="dash"), name="Perfect"))
            fig.update_layout(template="plotly_dark", xaxis_title="Actual °C", yaxis_title="Predicted °C")
            st.plotly_chart(fig, use_container_width=True)
        with col_b:
            st.metric("MAE", f"{res.mae:.3f} °C")
            st.metric("R²", f"{res.r2:.3f}")
            st.caption(f"Features: {', '.join(DEFAULT_FEATURES)} → {DEFAULT_TARGET}")

    # ── Diagnostics ──────────────────────────────────────────
    with tab_diag:
        st.subheader(f"🔬 Diagnostics — {model_choice}")
        res = results[model_choice]
        m1, m2 = st.columns(2)
        m1.metric("R² Score", f"{res.r2:.3f}")
        m2.metric("MAE", f"{res.mae:.3f} °C")

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Residual distribution**")
            st.plotly_chart(
                px.histogram(x=res.residuals, nbins=40, title="Residuals (Actual − Predicted)",
                             color_discrete_sequence=["#00b4d8"]),
                use_container_width=True,
            )
        with c2:
            st.markdown("**Residuals vs Predicted**")
            fig_r = px.scatter(x=res.y_pred, y=res.residuals,
                               labels={"x": "Predicted °C", "y": "Residual"},
                               color_discrete_sequence=["#457b9d"])
            fig_r.add_hline(y=0, line_dash="dash", line_color="#e63946")
            st.plotly_chart(fig_r, use_container_width=True)

        coefs = res.coefficients()
        imps = res.feature_importances()
        if coefs:
            st.markdown("**Regression coefficients** (impact on temperature, standardised features)")
            cdf = pd.DataFrame({"Feature": list(coefs), "Coefficient": list(coefs.values())})
            st.plotly_chart(
                px.bar(cdf, x="Feature", y="Coefficient", color="Coefficient",
                       color_continuous_scale="RdBu", title="Feature Coefficients"),
                use_container_width=True,
            )
        elif imps:
            st.markdown("**Feature importances**")
            idf = pd.DataFrame({"Feature": list(imps), "Importance": list(imps.values())})
            st.plotly_chart(
                px.bar(idf, x="Feature", y="Importance", color="Importance",
                       color_continuous_scale="Greens", title="Feature Importances"),
                use_container_width=True,
            )

    # ── Forecast ─────────────────────────────────────────────
    with tab_forecast:
        st.subheader(f"🔮 {horizon}-Day Temperature Forecast")
        st.caption("True multi-step time-series forecasting of future, unseen dates.")

        method = st.radio("Method", ["Lag-feature ML (recursive)", "ARIMA"], horizontal=True)
        recent = df.tail(180)
        if method.startswith("Lag"):
            fc = _forecast_lag(city, horizon, model_choice)
            bt = _backtest(city, horizon, model_choice)
            st.info(f"Backtest on last {horizon} days — MAE: **{bt['mae']:.2f} °C**, R²: **{bt['r2']:.2f}**")
        else:
            fc = _forecast_arima(city, horizon)

        fig_fc = go.Figure()
        fig_fc.add_trace(go.Scatter(x=recent["date"], y=recent["meantemp"], mode="lines",
                                    name="History", line=dict(color="#00b4d8")))
        fig_fc.add_trace(go.Scatter(x=fc["date"], y=fc["forecast"], mode="lines",
                                    name="Forecast", line=dict(color="#e63946", dash="dash")))
        if "lower" in fc.columns:
            fig_fc.add_trace(go.Scatter(
                x=list(fc["date"]) + list(fc["date"][::-1]),
                y=list(fc["upper"]) + list(fc["lower"][::-1]),
                fill="toself", fillcolor="rgba(230,57,70,0.15)",
                line=dict(color="rgba(0,0,0,0)"), name="80% interval",
            ))
        fig_fc.update_layout(xaxis_title="Date", yaxis_title="Temperature (°C)", hovermode="x unified")
        st.plotly_chart(fig_fc, use_container_width=True)
        with st.expander("📋 Forecast table"):
            st.dataframe(fc, use_container_width=True, hide_index=True)

    # ── Anomalies ────────────────────────────────────────────
    with tab_anom:
        st.subheader("🚨 Anomaly / Extreme-Weather Detection")
        st.caption(f"Days where **{PRETTY[parameter]}** deviates ≥ {anomaly_threshold:.1f}σ from the seasonal norm.")
        flagged = _detect(city, parameter, anomaly_threshold)
        summ = anomaly_summary(flagged)
        a1, a2, a3 = st.columns(3)
        a1.metric("Total anomalies", summ["total"])
        a2.metric("Unusually high", summ["high"])
        a3.metric("Unusually low", summ["low"])

        anoms = flagged[flagged["is_anomaly"]]
        fig_a = go.Figure()
        fig_a.add_trace(go.Scatter(x=flagged["date"], y=flagged[parameter], mode="lines",
                                   name="Observed", line=dict(color="#00b4d8")))
        fig_a.add_trace(go.Scatter(x=flagged["date"], y=flagged["seasonal_norm"], mode="lines",
                                   name="Seasonal norm", line=dict(color="#8d99ae", dash="dot")))
        fig_a.add_trace(go.Scatter(x=anoms["date"], y=anoms[parameter], mode="markers",
                                   name="Anomaly", marker=dict(color="#e63946", size=8, symbol="x")))
        fig_a.update_layout(xaxis_title="Date", yaxis_title=PRETTY[parameter], hovermode="x unified")
        st.plotly_chart(fig_a, use_container_width=True)
        with st.expander("📋 Flagged days"):
            st.dataframe(
                anoms[["date", parameter, "seasonal_norm", "deviation", "zscore", "anomaly_type"]],
                use_container_width=True, hide_index=True,
            )

    # ── Live Weather ─────────────────────────────────────────
    with tab_live:
        render_live(city_meta, api_key)

    # ── Reports ──────────────────────────────────────────────
    with tab_report:
        st.subheader("📑 Downloadable Reports")
        st.download_button(
            "⬇️ Filtered data (CSV)",
            data=dataframe_to_csv_bytes(filtered_df),
            file_name=f"{city.lower()}_weather_filtered.csv",
            mime="text/csv",
        )
        st.download_button(
            "⬇️ Model comparison (CSV)",
            data=dataframe_to_csv_bytes(table),
            file_name=f"{city.lower()}_model_comparison.csv",
            mime="text/csv",
        )
        flagged = _detect(city, parameter, anomaly_threshold)
        summary = {
            "Avg Temperature": f"{filtered_df['meantemp'].mean():.1f} °C",
            "Avg Humidity": f"{filtered_df['humidity'].mean():.1f} %",
            "Avg Wind Speed": f"{filtered_df['wind_speed'].mean():.1f} km/h",
            "Avg Pressure": f"{filtered_df['meanpressure'].mean():.1f} hPa",
            "Rows analysed": f"{len(filtered_df)}",
        }
        pdf_bytes = build_pdf_report(
            title="Weather Analysis Report",
            city=city,
            summary=summary,
            model_table=table,
            anomaly_summary=anomaly_summary(flagged),
            date_range=(str(start_date), str(end_date)),
        )
        st.download_button(
            "⬇️ Full report (PDF)",
            data=pdf_bytes,
            file_name=f"{city.lower()}_weather_report.pdf",
            mime="application/pdf",
        )
else:
    # Live-only city (no bundled history): render just the live section.
    render_live(city_meta, api_key)
