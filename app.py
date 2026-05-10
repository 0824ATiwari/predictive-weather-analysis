import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

# ── Page Config ──────────────────────────────────────────────
st.set_page_config(
    page_title="AI Weather Monitoring Dashboard",
    page_icon="🌤️",
    layout="wide",
    initial_sidebar_state="expanded"
)
hide_streamlit_style = """
<style>
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}

</style>
"""

st.markdown(hide_streamlit_style, unsafe_allow_html=True)

# ── Title ─────────────────────────────────────────────────────
st.title("🌦️ AI-Driven Hyper-Local Weather Monitoring System")
st.markdown("**Real-time weather data visualization | Delhi, India**")
st.divider()

# ── Load Data ─────────────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv("DailyDelhiClimateTrain.csv")

    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

    df['date'] = pd.to_datetime(df['date'])

    return df

df = load_data()

# ── Train ML Model ────────────────────────────────────────────
@st.cache_data
def train_model(df):
    X = df[["humidity", "wind_speed", "meanpressure"]]
    y = df["meantemp"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    return model, y_test, y_pred, mae

model, y_test, y_pred, mae = train_model(df)

# ── Sidebar ───────────────────────────────────────────────────
st.sidebar.header("🔧 Filters")
start_date = st.sidebar.date_input("Start Date", df['date'].min())
end_date   = st.sidebar.date_input("End Date",   df['date'].max())
parameter  = st.sidebar.selectbox(
    "Select Parameter",
    ["meantemp", "humidity", "wind_speed", "meanpressure"]
)
st.sidebar.divider()
st.sidebar.markdown("### 🤖 ML Model Performance")
st.sidebar.success(f"Model MAE: **{mae:.2f} °C**")
st.sidebar.caption("Lower MAE = better prediction accuracy")

# ── Filter Data ───────────────────────────────────────────────
mask = (df['date'] >= pd.Timestamp(start_date)) & \
       (df['date'] <= pd.Timestamp(end_date))
filtered_df = df[mask]

# ── KPI Metric Cards ──────────────────────────────────────────
col1, col2, col3, col4 = st.columns(4)
col1.metric("🌡️ Avg Temperature", f"{filtered_df['meantemp'].mean():.1f} °C")
col2.metric("💧 Avg Humidity",    f"{filtered_df['humidity'].mean():.1f} %")
col3.metric("💨 Avg Wind Speed",  f"{filtered_df['wind_speed'].mean():.1f} km/h")
col4.metric("🔵 Avg Pressure",    f"{filtered_df['meanpressure'].mean():.1f} hPa")

st.divider()

# ── Main Line Chart ───────────────────────────────────────────
st.subheader(f"📈 {parameter.replace('_', ' ').title()} Over Time")
fig_line = px.line(
    filtered_df, x='date', y=parameter,
    title=f"{parameter.replace('_', ' ').title()} Trend",
    color_discrete_sequence=["#00b4d8"]
)
fig_line.update_layout(
    xaxis_title="Date",
    yaxis_title=parameter.replace('_', ' ').title(),
    hovermode="x unified"
)
st.plotly_chart(fig_line, use_container_width=True)

st.divider()

# ── ML Prediction Section ─────────────────────────────────────
st.subheader("🔮 AI Prediction — Actual vs Predicted Temperature")

col_ml1, col_ml2 = st.columns([2, 1])

with col_ml1:
    fig_scatter = go.Figure()
    fig_scatter.add_trace(go.Scatter(
        x=y_test, y=y_pred,
        mode='markers',
        marker=dict(color='#00b4d8', opacity=0.6, size=5),
        name='Predictions'
    ))
    # Perfect prediction line
    min_val = min(y_test.min(), y_pred.min())
    max_val = max(y_test.max(), y_pred.max())
    fig_scatter.add_trace(go.Scatter(
        x=[min_val, max_val], y=[min_val, max_val],
        mode='lines',
        line=dict(color='#e63946', dash='dash', width=2),
        name='Perfect Prediction'
    ))
    fig_scatter.update_layout(
        title="Actual vs Predicted Temperature (°C)",
        xaxis_title="Actual Temperature",
        yaxis_title="Predicted Temperature",
        template="plotly_dark"
    )
    st.plotly_chart(fig_scatter, use_container_width=True)

with col_ml2:
    st.markdown("### 📌 How to Read This")
    st.markdown("""
    - Each **dot** is one day's prediction
    - The **red dashed line** is perfect accuracy
    - Dots close to the line = accurate prediction
    - **MAE of ~2°C** means our model is off by just 2 degrees on average
    """)
    st.markdown("### 🧠 Features Used")
    st.markdown("""
    Our ML model predicts **temperature** using:
    - 💧 Humidity
    - 💨 Wind Speed
    - 🔵 Atmospheric Pressure
    """)

st.divider()

# ── All Parameters Side by Side ───────────────────────────────
st.subheader("📊 All Parameters Overview")
col_a, col_b = st.columns(2)

with col_a:
    fig_temp = px.line(filtered_df, x='date', y='meantemp',
                       title="Temperature (°C)",
                       color_discrete_sequence=["#e63946"])
    st.plotly_chart(fig_temp, use_container_width=True)

    fig_wind = px.line(filtered_df, x='date', y='wind_speed',
                       title="Wind Speed (km/h)",
                       color_discrete_sequence=["#2a9d8f"])
    st.plotly_chart(fig_wind, use_container_width=True)

with col_b:
    fig_hum = px.line(filtered_df, x='date', y='humidity',
                      title="Humidity (%)",
                      color_discrete_sequence=["#457b9d"])
    st.plotly_chart(fig_hum, use_container_width=True)

    fig_pres = px.line(filtered_df, x='date', y='meanpressure',
                       title="Pressure (hPa)",
                       color_discrete_sequence=["#f4a261"])
    st.plotly_chart(fig_pres, use_container_width=True)

st.divider()

# ── Correlation Heatmap ───────────────────────────────────────
st.subheader("🔥 Parameter Correlation Heatmap")
corr = filtered_df[['meantemp','humidity','wind_speed','meanpressure']].corr()
fig_heat = go.Figure(data=go.Heatmap(
    z=corr.values,
    x=corr.columns,
    y=corr.columns,
    colorscale='RdBu',
    zmin=-1, zmax=1,
    text=corr.values.round(2),
    texttemplate="%{text}"
))
fig_heat.update_layout(title="Correlation Between Weather Parameters")
st.plotly_chart(fig_heat, use_container_width=True)

st.divider()

# ── Raw Data Table ────────────────────────────────────────────
with st.expander("📋 View Raw Data"):
    st.dataframe(filtered_df, use_container_width=True)