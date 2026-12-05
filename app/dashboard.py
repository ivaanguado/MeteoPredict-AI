
from pathlib import Path
import sys

import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0,
    str(PROJECT_ROOT / "src"),
)


st.set_page_config(
    page_title="MeteoPredict AI",
    page_icon="🌤️",
    layout="wide",
    initial_sidebar_state="expanded",
)

from views.weather_forecast import render as render_weather_forecast
from views.comparison import render as render_comparison

def load_css():

    css_path = (
        PROJECT_ROOT
        / "app"
        / "styles"
        / "main.css"
    )

    st.markdown(
        f"<style>{css_path.read_text(encoding='utf-8')}</style>",
        unsafe_allow_html=True,
    )


def render_header():

    st.markdown(
        """
        <div class="app-header">
            <div class="app-title">
                🌤️ Meteo<span class="app-accent">Predict</span> AI
            </div>
            <div class="app-subtitle">
                WEATHER INTELLIGENCE PLATFORM
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar():

    with st.sidebar:

        st.markdown("## 🌤️ MeteoPredict AI")

        st.caption("Weather Intelligence Platform")

        st.divider()

        page = st.radio(
            "Navigation",
            [
                "Weather Forecast",
                "Model Comparison",
                "Model Performance",
            ],
            label_visibility="collapsed",
        )

        st.divider()

        st.markdown("### Location")

        st.markdown("📍 Valladolid, Spain")

        st.caption("41.6523° N · 4.7245° W")

        st.divider()

        st.markdown("### Project Information")

        st.caption("Main model: XGBoost")
        st.caption("Forecast horizon: 24 hours")
        st.caption("Data provider: Open-Meteo")
        st.caption("Historical dataset: 2021–2025")

    return page


def render_footer():

    st.markdown(
        """
        <div class="app-footer">
            MeteoPredict AI · Machine Learning & Weather Analytics
            <br>
            Powered by Open-Meteo, XGBoost and Streamlit
        </div>
        """,
        unsafe_allow_html=True,
    )


def main():

    load_css()

    page = render_sidebar()

    render_header()

    if page == "Weather Forecast":

        render_weather_forecast()

    elif page == "Model Comparison":

        render_comparison()
        
    elif page == "Model Performance":

        st.subheader("Model Performance")

        st.info("Model performance module under development.")

    render_footer()


if __name__ == "__main__":

    main()
