
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "valladolid_weather_2021_2025.csv"
)

PROCESSED_DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "weather_features.parquet"
)

TEMPERATURE_LAGS = [1, 2, 3, 6, 12, 24, 48, 72, 168]

ROLLING_MEAN_WINDOWS = [3, 6, 12, 24]

ROLLING_STD_WINDOWS = [6, 24]

TREND_WINDOWS = [1, 3, 6, 24]

WEATHER_FEATURES = [
    "relative_humidity_2m",
    "surface_pressure",
    "precipitation",
    "cloud_cover",
    "wind_speed_10m",
    "shortwave_radiation",
]

MAX_HORIZON = 24


def build_historical_features(
    df: pd.DataFrame,
) -> pd.DataFrame:

    df = df.copy()

    df["datetime_utc"] = pd.to_datetime(
        df["datetime_utc"],
        utc=True,
    )

    df = df.sort_values("datetime_utc").reset_index(drop=True)

    temperature = df["temperature_2m"]

    features = pd.DataFrame()

    features["origin_datetime_utc"] = df["datetime_utc"]

    features["temperature_current"] = temperature

    # Historical temperature lags
    for lag in TEMPERATURE_LAGS:

        features[f"temperature_lag_{lag}"] = (
            temperature.shift(lag)
        )

    # Rolling temperature averages
    for window in ROLLING_MEAN_WINDOWS:

        features[f"temperature_mean_{window}h"] = (
            temperature.rolling(window).mean()
        )

    # Rolling temperature variability
    for window in ROLLING_STD_WINDOWS:

        features[f"temperature_std_{window}h"] = (
            temperature.rolling(window).std()
        )

    # Temperature trends
    for window in TREND_WINDOWS:

        features[f"temperature_trend_{window}h"] = (
            temperature - temperature.shift(window)
        )

    # Historical meteorological variables
    for column in WEATHER_FEATURES:

        features[column] = df[column]

    return features


def add_calendar_features(
    df: pd.DataFrame,
) -> pd.DataFrame:

    df = df.copy()

    target_datetime = df["target_datetime_utc"]

    hour = target_datetime.dt.hour

    day_of_year = target_datetime.dt.day_of_year

    days_in_year = np.where(
        target_datetime.dt.is_leap_year,
        366,
        365,
    )

    df["hour_sin"] = np.sin(
        2 * np.pi * hour / 24
    )

    df["hour_cos"] = np.cos(
        2 * np.pi * hour / 24
    )

    df["year_sin"] = np.sin(
        2 * np.pi * (day_of_year - 1) / days_in_year
    )

    df["year_cos"] = np.cos(
        2 * np.pi * (day_of_year - 1) / days_in_year
    )

    return df


def build_supervised_dataset(
    df: pd.DataFrame,
) -> pd.DataFrame:

    df = df.copy()

    df["datetime_utc"] = pd.to_datetime(
        df["datetime_utc"],
        utc=True,
    )

    df = df.sort_values("datetime_utc").reset_index(drop=True)

    historical_features = build_historical_features(df)

    datasets = []

    for horizon in range(1, MAX_HORIZON + 1):

        horizon_df = historical_features.copy()

        horizon_df["horizon_hours"] = horizon

        horizon_df["target_datetime_utc"] = (
            horizon_df["origin_datetime_utc"]
            + pd.to_timedelta(horizon, unit="h")
        )

        horizon_df["target_temperature"] = (
            df["temperature_2m"].shift(-horizon)
        )

        horizon_df = add_calendar_features(horizon_df)

        datasets.append(horizon_df)

    result = pd.concat(
        datasets,
        ignore_index=True,
    )

    result = result.dropna()

    result = result.sort_values(
        ["origin_datetime_utc", "horizon_hours"]
    ).reset_index(drop=True)

    return result


if __name__ == "__main__":

    df = pd.read_csv(
        RAW_DATA_PATH,
        parse_dates=["datetime_utc"],
    )

    dataset = build_supervised_dataset(df)

    PROCESSED_DATA_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    dataset.to_parquet(
        PROCESSED_DATA_PATH,
        index=False,
    )

    metadata_columns = [
        "origin_datetime_utc",
        "target_datetime_utc",
        "target_temperature",
    ]

    feature_columns = [
        column
        for column in dataset.columns
        if column not in metadata_columns
    ]

    print("\n--- FEATURE ENGINEERING SUMMARY ---")

    print(f"Original rows: {len(df):,}")
    print(f"Processed rows: {len(dataset):,}")
    print(f"Total columns: {len(dataset.columns)}")
    print(f"Model features: {len(feature_columns)}")
    print(f"Missing values: {dataset.isna().sum().sum()}")
    print(f"Maximum horizon: {dataset['horizon_hours'].max()}")

    print("\n--- MODEL FEATURES ---")

    for index, column in enumerate(feature_columns, start=1):
        print(f"{index}. {column}")

    print("\n--- SAMPLE RECORDS ---")

    print(
        dataset[
            [
                "origin_datetime_utc",
                "target_datetime_utc",
                "horizon_hours",
                "temperature_current",
                "target_temperature",
            ]
        ].head(10).to_string(index=False)
    )

    print(f"\nDataset saved to: {PROCESSED_DATA_PATH}")
