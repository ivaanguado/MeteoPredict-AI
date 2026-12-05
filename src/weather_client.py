
from pathlib import Path

import pandas as pd
import requests


API_URL = "https://archive-api.open-meteo.com/v1/archive"

LATITUDE = 41.6523
LONGITUDE = -4.7245

HOURLY_VARIABLES = [
    "temperature_2m",
    "relative_humidity_2m",
    "surface_pressure",
    "precipitation",
    "cloud_cover",
    "wind_speed_10m",
    "shortwave_radiation",
]

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"


def fetch_historical_weather(
    start_date: str,
    end_date: str,
    latitude: float = LATITUDE,
    longitude: float = LONGITUDE,
) -> pd.DataFrame:

    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": ",".join(HOURLY_VARIABLES),
        "timezone": "UTC",
        "models": "era5",
    }

    print("Requesting historical weather data...")

    response = requests.get(
        API_URL,
        params=params,
        timeout=120,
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

    return df


def save_historical_weather(df: pd.DataFrame) -> Path:

    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

    output_path = RAW_DATA_DIR / "valladolid_weather_2021_2025.csv"

    df.to_csv(output_path, index=False)

    return output_path


if __name__ == "__main__":

    df = fetch_historical_weather(
        start_date="2021-01-01",
        end_date="2025-12-31",
    )

    output_path = save_historical_weather(df)

    print("\n--- DATASET SUMMARY ---")
    print(f"Rows: {len(df):,}")
    print(f"Columns: {len(df.columns)}")
    print(f"Start date: {df['datetime_utc'].min()}")
    print(f"End date: {df['datetime_utc'].max()}")

    print("\n--- FIRST RECORDS ---")
    print(df.head().to_string(index=False))

    print("\n--- MISSING VALUES ---")
    print(df.isna().sum())

    print(f"\nDataset saved to: {output_path}")
