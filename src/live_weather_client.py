
import pandas as pd
import requests

from weather_client import (
    LATITUDE,
    LONGITUDE,
    HOURLY_VARIABLES,
)


API_URL = "https://api.open-meteo.com/v1/forecast"

PAST_DAYS = 10
FORECAST_DAYS = 3

REQUIRED_HISTORY_HOURS = 169


def fetch_live_weather(
    latitude: float = LATITUDE,
    longitude: float = LONGITUDE,
):

    request_time = pd.Timestamp.now(tz="UTC")

    params = {
        "latitude": latitude,
        "longitude": longitude,
        "hourly": ",".join(HOURLY_VARIABLES),
        "timezone": "UTC",
        "past_days": PAST_DAYS,
        "forecast_days": FORECAST_DAYS,
    }

    print("Requesting recent weather and forecast data...")

    response = requests.get(
        API_URL,
        params=params,
        timeout=60,
    )

    response.raise_for_status()

    data = response.json()

    df = pd.DataFrame(data["hourly"])

    df = df.rename(
        columns={"time": "datetime_utc"}
    )

    df["datetime_utc"] = pd.to_datetime(
        df["datetime_utc"],
        utc=True,
    )

    df = df.sort_values(
        "datetime_utc"
    ).reset_index(drop=True)

    origin = request_time.floor("h") - pd.Timedelta(hours=1)

    history = df[
        df["datetime_utc"] <= origin
    ].copy()

    forecast = df[
        df["datetime_utc"] > origin
    ].copy()

    validate_recent_history(history, origin)

    expected_forecast = pd.date_range(
        start=origin + pd.Timedelta(hours=1),
        periods=24,
        freq="h",
    )

    forecast_dates = pd.DatetimeIndex(
        forecast["datetime_utc"]
    )

    if not expected_forecast.isin(forecast_dates).all():
        raise ValueError(
            "Incomplete Open-Meteo forecast."
        )

    if forecast.loc[
        forecast["datetime_utc"].isin(expected_forecast),
        "temperature_2m",
    ].isna().any():
        raise ValueError(
            "Missing forecast temperatures."
        )

    return {
        "request_time_utc": request_time,
        "origin_datetime_utc": origin,
        "history": history,
        "forecast": forecast,
    }


def validate_recent_history(
    history: pd.DataFrame,
    origin: pd.Timestamp,
):

    if len(history) < REQUIRED_HISTORY_HOURS:
        raise ValueError(
            "Insufficient historical weather data."
        )

    recent_history = history.tail(
        REQUIRED_HISTORY_HOURS
    )

    if recent_history.isna().any().any():
        raise ValueError(
            "Missing values in recent weather data."
        )

    if recent_history["datetime_utc"].duplicated().any():
        raise ValueError(
            "Duplicate weather timestamps."
        )

    expected_dates = pd.date_range(
        end=origin,
        periods=REQUIRED_HISTORY_HOURS,
        freq="h",
    )

    actual_dates = pd.DatetimeIndex(
        recent_history["datetime_utc"]
    )

    if not actual_dates.equals(expected_dates):
        raise ValueError(
            "Historical weather data contains temporal gaps."
        )


if __name__ == "__main__":

    result = fetch_live_weather()

    history = result["history"]
    forecast = result["forecast"]

    print("\n--- LIVE WEATHER SUMMARY ---")

    print(
        f"Request time: "
        f"{result['request_time_utc']}"
    )

    print(
        f"Forecast origin: "
        f"{result['origin_datetime_utc']}"
    )

    print(f"Historical rows: {len(history)}")
    print(f"Forecast rows: {len(forecast)}")

    print(
        f"Historical missing values: "
        f"{history.isna().sum().sum()}"
    )

    print("\n--- LATEST HISTORICAL RECORDS ---")

    print(
        history.tail(5).to_string(index=False)
    )

    print("\n--- OPEN-METEO FORECAST ---")

    print(
        forecast[
            [
                "datetime_utc",
                "temperature_2m",
            ]
        ].head(10).to_string(index=False)
    )

    print(
        "\nLive weather retrieval completed successfully."
    )
