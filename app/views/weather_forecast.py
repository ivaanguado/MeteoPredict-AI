
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from forecast import generate_forecast
from live_weather_client import fetch_live_weather
from model_comparison import load_models


@st.cache_resource
def get_models():

    return load_models()


@st.cache_data(ttl=600, show_spinner=False)
def get_forecast_data():

    weather = fetch_live_weather()

    random_forest, xgboost = get_models()

    predictions = generate_forecast(
        history=weather["history"],
        open_meteo_forecast=weather["forecast"],
        random_forest=random_forest,
        xgboost=xgboost,
        horizon=24,
    )

    predictions["generated_at_utc"] = pd.Timestamp.now(
        tz="UTC"
    )

    return {
        "history": weather["history"],
        "predictions": predictions,
        "origin_datetime_utc":
            weather["origin_datetime_utc"],
    }



def render_weather_hero(history):

    latest = history.iloc[-1]

    temperature = latest["temperature_2m"]
    humidity = latest["relative_humidity_2m"]
    wind = latest["wind_speed_10m"]
    pressure = latest["surface_pressure"]
    cloud_cover = latest["cloud_cover"]

    if cloud_cover >= 80:
        weather_icon = "☁️"
        description = "Overcast"
    elif cloud_cover >= 40:
        weather_icon = "⛅"
        description = "Partly cloudy"
    else:
        weather_icon = "☀️"
        description = "Low cloud cover"

    if latest["precipitation"] > 0:
        weather_icon = "🌧️"
        description = "Precipitation"

    st.html(f"""
        <div class="weather-hero">

            <div class="weather-main">

                <div>
                    <div class="weather-location">
                        📍 Valladolid, Spain
                    </div>

                    <div class="weather-temperature">
                        {temperature:.1f} °C
                    </div>

                    <div class="weather-description">
                        Latest available model estimate · {description}
                    </div>
                </div>

                <div class="weather-icon">
                    {weather_icon}
                </div>

            </div>

            <div class="weather-details">

                <div class="weather-detail">
                    <div class="weather-detail-label">
                        💧 HUMIDITY
                    </div>
                    <div class="weather-detail-value">
                        {humidity:.0f} %
                    </div>
                </div>

                <div class="weather-detail">
                    <div class="weather-detail-label">
                        💨 WIND SPEED
                    </div>
                    <div class="weather-detail-value">
                        {wind:.1f} km/h
                    </div>
                </div>

                <div class="weather-detail">
                    <div class="weather-detail-label">
                        🧭 PRESSURE
                    </div>
                    <div class="weather-detail-value">
                        {pressure:.1f} hPa
                    </div>
                </div>

                <div class="weather-detail">
                    <div class="weather-detail-label">
                        ☁️ CLOUD COVER
                    </div>
                    <div class="weather-detail-value">
                        {cloud_cover:.0f} %
                    </div>
                </div>

            </div>

        </div>
    """)


def render_forecast_metrics(predictions):

    temperature = predictions["xgboost_prediction"]

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "❄️ Minimum temperature",
        f"{temperature.min():.2f} °C",
    )

    col2.metric(
        "☀️ Maximum temperature",
        f"{temperature.max():.2f} °C",
    )

    col3.metric(
        "🌡️ Average temperature",
        f"{temperature.mean():.2f} °C",
    )

    col4.metric(
        "🎯 Historical test MAE",
        "1.53 °C",
        help="XGBoost retrospective evaluation on 2025 ERA5 data.",
    )


def render_forecast_chart(
    history,
    predictions,
    origin,
    history_hours,
    show_external,
):

    recent_history = history.tail(history_hours)

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=recent_history["datetime_utc"],
            y=recent_history["temperature_2m"],
            name="Recent weather",
            mode="lines",
            line=dict(
                color="#94A3B8",
                width=2,
            ),
            hovertemplate="%{y:.2f} °C<extra></extra>",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=predictions["target_datetime_utc"],
            y=predictions["xgboost_prediction"],
            name="XGBoost",
            mode="lines+markers",
            line=dict(
                color="#38BDF8",
                width=3,
            ),
            marker=dict(size=5),
            hovertemplate="%{y:.2f} °C<extra></extra>",
        )
    )

    if show_external:

        fig.add_trace(
            go.Scatter(
                x=predictions["target_datetime_utc"],
                y=predictions["open_meteo_prediction"],
                name="Open-Meteo",
                mode="lines",
                line=dict(
                    color="#FBBF24",
                    width=2,
                    dash="dash",
                ),
                hovertemplate="%{y:.2f} °C<extra></extra>",
            )
        )

    fig.add_vline(
        x=origin.isoformat(),
        line_width=1,
        line_dash="dot",
        line_color="#94A3B8",
    )

    fig.add_vrect(
        x0=origin,
        x1=predictions["target_datetime_utc"].iloc[-1],
        fillcolor="#38BDF8",
        opacity=0.05,
        line_width=0,
        layer="below",
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#111E30",
        plot_bgcolor="#111E30",
        height=440,
        margin=dict(l=20, r=20, t=30, b=20),
        hovermode="x unified",
        font=dict(color="#CBD5E1"),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
        ),
        xaxis=dict(
            title="Date and time (UTC)",
            gridcolor="#22354D",
        ),
        yaxis=dict(
            title="Temperature (°C)",
            gridcolor="#22354D",
        ),
    )

    st.plotly_chart(
        fig,
        width="stretch",
        config={"displaylogo": False},
    )


def render_forecast_table(predictions):

    st.subheader("Hourly Temperature Forecast")

    table = predictions[
        [
            "target_datetime_utc",
            "horizon_hours",
            "xgboost_prediction",
            "open_meteo_prediction",
        ]
    ].copy()

    table["difference"] = (
        table["xgboost_prediction"]
        - table["open_meteo_prediction"]
    )

    table["target_datetime_utc"] = (
        table["target_datetime_utc"]
        .dt.strftime("%d %b %Y · %H:%M")
    )

    table = table.rename(
        columns={
            "target_datetime_utc": "Date and time (UTC)",
            "horizon_hours": "Horizon (h)",
            "xgboost_prediction": "XGBoost (°C)",
            "open_meteo_prediction": "Open-Meteo (°C)",
            "difference": "Difference (°C)",
        }
    )

    st.dataframe(
        table,
        hide_index=True,
        width="stretch",
        height=360,
        column_config={
            "XGBoost (°C)": st.column_config.NumberColumn(
                format="%.2f"
            ),
            "Open-Meteo (°C)": st.column_config.NumberColumn(
                format="%.2f"
            ),
            "Difference (°C)": st.column_config.NumberColumn(
                format="%.2f"
            ),
        },
    )

    st.caption(
        "Differences between forecasts do not represent "
        "prediction errors."
    )

    st.download_button(
        label="Download forecast CSV",
        data=predictions.to_csv(index=False),
        file_name="meteopredict_forecast.csv",
        mime="text/csv",
        icon=":material/download:",
    )


def render():

    st.subheader("Weather Forecast")

    st.caption(
        "Machine learning-powered temperature forecasting "
        "for Valladolid, Spain."
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        horizon = st.slider(
            "Forecast horizon (hours)",
            min_value=1,
            max_value=24,
            value=24,
        )

    with col2:

        history_hours = st.selectbox(
            "Historical period",
            options=[24, 48, 72, 168],
            index=0,
            format_func=lambda value: f"Last {value} hours",
        )

    with col3:

        show_external = st.toggle(
            "Compare with Open-Meteo",
            value=True,
        )

        refresh = st.button(
            "Refresh weather data",
            icon=":material/refresh:",
            width="stretch",
        )

    if refresh:
        get_forecast_data.clear()

    try:

        with st.spinner("Loading weather data and predictions..."):

            result = get_forecast_data()

    except Exception as exc:

        st.error(
            f"Unable to generate forecast: {exc}"
        )

        return

    history = result["history"]

    predictions = (
        result["predictions"]
        .head(horizon)
        .copy()
    )

    origin = result["origin_datetime_utc"]

    render_weather_hero(history)

    st.caption(
        f"Forecast origin: {origin:%d %b %Y · %H:%M} UTC"
    )

    render_forecast_metrics(predictions)

    st.subheader("Temperature Forecast")

    render_forecast_chart(
        history,
        predictions,
        origin,
        history_hours,
        show_external,
    )

    render_forecast_table(predictions)

    st.info(
        "Recent weather inputs are model-derived estimates "
        "from Open-Meteo. Historical accuracy metrics are "
        "based on ERA5 reanalysis data and may differ from "
        "real-time forecasting performance."
    )
