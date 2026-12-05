
import plotly.graph_objects as go
import streamlit as st

from views.weather_forecast import get_forecast_data


MODEL_COLUMNS = {
    "XGBoost": "xgboost_prediction",
    "Random Forest": "random_forest_prediction",
    "Persistence": "persistence_prediction",
    "Seasonal Naive": "seasonal_naive_prediction",
    "Open-Meteo": "open_meteo_prediction",
}

MODEL_COLORS = {
    "XGBoost": "#38BDF8",
    "Random Forest": "#22C55E",
    "Persistence": "#F97316",
    "Seasonal Naive": "#A78BFA",
    "Open-Meteo": "#FBBF24",
}


def render_comparison_metrics(predictions):

    xgboost = predictions["xgboost_prediction"]
    random_forest = predictions["random_forest_prediction"]
    external = predictions["open_meteo_prediction"]

    difference = (xgboost - external).abs()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "XGBoost average",
        f"{xgboost.mean():.2f} °C",
    )

    col2.metric(
        "Random Forest average",
        f"{random_forest.mean():.2f} °C",
    )

    col3.metric(
        "Open-Meteo average",
        f"{external.mean():.2f} °C",
    )

    col4.metric(
        "Mean absolute difference",
        f"{difference.mean():.2f} °C",
        help="Average absolute difference between XGBoost and Open-Meteo. This is not a prediction error.",
    )


def configure_chart(fig, height=440):

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#111E30",
        plot_bgcolor="#111E30",
        height=height,
        margin=dict(l=20, r=20, t=35, b=20),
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

    return fig


def render_comparison_chart(
    predictions,
    selected_models,
):

    fig = go.Figure()

    for model in selected_models:

        column = MODEL_COLUMNS[model]

        fig.add_trace(
            go.Scatter(
                x=predictions["target_datetime_utc"],
                y=predictions[column],
                name=model,
                mode="lines+markers",
                line=dict(
                    color=MODEL_COLORS[model],
                    width=3 if model == "XGBoost" else 2,
                    dash="dash" if model == "Open-Meteo" else "solid",
                ),
                marker=dict(size=4),
                hovertemplate="%{y:.2f} °C<extra></extra>",
            )
        )

    configure_chart(fig)

    st.plotly_chart(
        fig,
        width="stretch",
        config={"displaylogo": False},
    )


def render_difference_chart(
    predictions,
    selected_models,
):

    fig = go.Figure()

    for model in selected_models:

        if model == "Open-Meteo":
            continue

        difference = (
            predictions[MODEL_COLUMNS[model]]
            - predictions["open_meteo_prediction"]
        )

        fig.add_trace(
            go.Scatter(
                x=predictions["target_datetime_utc"],
                y=difference,
                name=model,
                mode="lines+markers",
                line=dict(
                    color=MODEL_COLORS[model],
                    width=2,
                ),
                marker=dict(size=4),
                hovertemplate="%{y:+.2f} °C<extra></extra>",
            )
        )

    fig.add_hline(
        y=0,
        line_color="#94A3B8",
        line_dash="dot",
        line_width=1,
    )

    configure_chart(fig, height=340)

    fig.update_yaxes(
        title="Difference from Open-Meteo (°C)"
    )

    st.plotly_chart(
        fig,
        width="stretch",
        config={"displaylogo": False},
    )

    st.caption(
        "Positive values indicate higher predicted temperatures "
        "than Open-Meteo. Negative values indicate lower "
        "predicted temperatures."
    )


def render_comparison_table(
    predictions,
    selected_models,
):

    table = predictions[
        [
            "target_datetime_utc",
            "horizon_hours",
        ]
    ].copy()

    table["target_datetime_utc"] = (
        table["target_datetime_utc"]
        .dt.strftime("%d %b %Y · %H:%M")
    )

    table = table.rename(
        columns={
            "target_datetime_utc": "Date and time (UTC)",
            "horizon_hours": "Horizon (h)",
        }
    )

    column_config = {}

    for model in selected_models:

        label = f"{model} (°C)"

        table[label] = predictions[
            MODEL_COLUMNS[model]
        ]

        column_config[label] = (
            st.column_config.NumberColumn(
                format="%.2f"
            )
        )

    st.dataframe(
        table,
        hide_index=True,
        width="stretch",
        height=360,
        column_config=column_config,
    )

    st.download_button(
        label="Download comparison CSV",
        data=table.to_csv(index=False),
        file_name="meteopredict_comparison.csv",
        mime="text/csv",
        icon=":material/download:",
    )


def render():

    st.subheader("Model Comparison")

    st.caption(
        "Compare machine learning models, statistical baselines "
        "and external weather forecasts."
    )

    col1, col2 = st.columns([2, 1])

    with col1:

        selected_models = st.multiselect(
            "Forecasting models",
            options=list(MODEL_COLUMNS.keys()),
            default=[
                "XGBoost",
                "Random Forest",
                "Open-Meteo",
            ],
        )

    with col2:

        horizon = st.slider(
            "Comparison horizon (hours)",
            min_value=1,
            max_value=24,
            value=24,
        )

    if not selected_models:

        st.warning(
            "Select at least one forecasting model."
        )

        return

    try:

        with st.spinner("Loading model predictions..."):

            result = get_forecast_data()

    except Exception as exc:

        st.error(
            f"Unable to load model comparison: {exc}"
        )

        return

    predictions = (
        result["predictions"]
        .head(horizon)
        .copy()
    )

    origin = result["origin_datetime_utc"]

    st.caption(
        f"Forecast origin: {origin:%d %b %Y · %H:%M} UTC"
    )

    render_comparison_metrics(predictions)

    st.caption(
        "Summary indicators always compare XGBoost, "
        "Random Forest and Open-Meteo."
    )

    st.subheader("Forecast Comparison")

    render_comparison_chart(
        predictions,
        selected_models,
    )

    st.subheader("Differences from Open-Meteo")

    if any(
        model != "Open-Meteo"
        for model in selected_models
    ):

        render_difference_chart(
            predictions,
            selected_models,
        )

    else:

        st.info(
            "Select another model to display forecast differences."
        )

    st.subheader("Hourly Model Comparison")

    render_comparison_table(
        predictions,
        selected_models,
    )

    st.info(
        "Open-Meteo is used as an external forecast reference, "
        "not as observed ground truth. Differences between "
        "forecasts do not represent prediction errors."
    )
