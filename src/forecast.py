
from pathlib import Path

import pandas as pd

from feature_engineering import (
    build_historical_features,
    add_calendar_features,
    MAX_HORIZON,
)

from live_weather_client import fetch_live_weather

from model_comparison import load_models

from baselines import (
    persistence_predict,
    seasonal_naive_predict,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

OUTPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "latest_forecast.csv"
)


def build_forecast_features(
    history: pd.DataFrame,
    horizon: int = MAX_HORIZON,
) -> pd.DataFrame:

    if not 1 <= horizon <= MAX_HORIZON:
        raise ValueError(
            f"Horizon must be between 1 and {MAX_HORIZON}."
        )

    historical_features = build_historical_features(
        history
    )

    latest_features = historical_features.tail(1)

    forecast_features = pd.concat(
        [latest_features.copy() for _ in range(horizon)],
        ignore_index=True,
    )

    forecast_features["horizon_hours"] = range(
        1,
        horizon + 1,
    )

    forecast_features["target_datetime_utc"] = (
        forecast_features["origin_datetime_utc"]
        + pd.to_timedelta(
            forecast_features["horizon_hours"],
            unit="h",
        )
    )

    forecast_features = add_calendar_features(
        forecast_features
    )

    if forecast_features.isna().any().any():
        raise ValueError(
            "Missing values in forecast features."
        )

    return forecast_features


def generate_forecast(
    history: pd.DataFrame,
    open_meteo_forecast: pd.DataFrame,
    random_forest,
    xgboost,
    horizon: int = MAX_HORIZON,
) -> pd.DataFrame:

    features = build_forecast_features(
        history,
        horizon,
    )

    feature_columns = list(
        random_forest.feature_names_in_
    )

    xgboost_features = (
        xgboost.get_booster().feature_names
    )

    if feature_columns != xgboost_features:
        raise ValueError(
            "Model feature definitions do not match."
        )

    X = features[feature_columns].astype("float32")

    results = features[
        [
            "origin_datetime_utc",
            "target_datetime_utc",
            "horizon_hours",
        ]
    ].copy()

    # Machine learning predictions

    results["xgboost_prediction"] = (
        xgboost.predict(X)
    )

    results["random_forest_prediction"] = (
        random_forest.predict(X)
    )

    # Baseline predictions

    results["persistence_prediction"] = (
        persistence_predict(features)
    )

    results["seasonal_naive_prediction"] = (
        seasonal_naive_predict(
            features,
            history,
        )
    )

    # External weather forecast

    external_forecast = open_meteo_forecast[
        [
            "datetime_utc",
            "temperature_2m",
        ]
    ].rename(
        columns={
            "datetime_utc": "target_datetime_utc",
            "temperature_2m": "open_meteo_prediction",
        }
    )

    results = results.merge(
        external_forecast,
        on="target_datetime_utc",
        how="left",
        validate="one_to_one",
    )

    if results.isna().any().any():
        raise ValueError(
            "Incomplete forecast results."
        )

    return results


def run_forecast(
    horizon: int = MAX_HORIZON,
):

    weather_data = fetch_live_weather()

    random_forest, xgboost = load_models()

    predictions = generate_forecast(
        history=weather_data["history"],
        open_meteo_forecast=weather_data["forecast"],
        random_forest=random_forest,
        xgboost=xgboost,
        horizon=horizon,
    )

    predictions["generated_at_utc"] = pd.Timestamp.now(
        tz="UTC"
    )

    return {
        "request_time_utc":
            weather_data["request_time_utc"],

        "origin_datetime_utc":
            weather_data["origin_datetime_utc"],

        "history":
            weather_data["history"],

        "predictions":
            predictions,
    }


if __name__ == "__main__":

    result = run_forecast(horizon=24)

    predictions = result["predictions"]

    print("\n--- FORECAST SUMMARY ---")

    print(
        f"Forecast origin: "
        f"{result['origin_datetime_utc']}"
    )

    print(f"Forecast rows: {len(predictions)}")

    print(
        f"Last available temperature: "
        f"{result['history']['temperature_2m'].iloc[-1]:.2f} C"
    )

    print("\n--- TEMPERATURE FORECAST ---\n")

    display_columns = [
        "target_datetime_utc",
        "horizon_hours",
        "xgboost_prediction",
        "random_forest_prediction",
        "persistence_prediction",
        "seasonal_naive_prediction",
        "open_meteo_prediction",
    ]

    print(
        predictions[display_columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.2f}",
        )
    )

    print("\n--- XGBOOST FORECAST SUMMARY ---")

    print(
        f"Minimum temperature: "
        f"{predictions['xgboost_prediction'].min():.2f} C"
    )

    print(
        f"Maximum temperature: "
        f"{predictions['xgboost_prediction'].max():.2f} C"
    )

    print(
        f"Average temperature: "
        f"{predictions['xgboost_prediction'].mean():.2f} C"
    )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    predictions.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    print(f"\nForecast saved to: {OUTPUT_PATH}")

    print("\nTemperature forecasting completed successfully.")
