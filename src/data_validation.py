
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "valladolid_weather_2021_2025.csv"
)


def validate_weather_data(df: pd.DataFrame) -> bool:

    df = df.copy()

    df["datetime_utc"] = pd.to_datetime(
        df["datetime_utc"],
        utc=True,
    )

    expected_dates = pd.date_range(
        start="2021-01-01 00:00:00",
        end="2025-12-31 23:00:00",
        freq="h",
        tz="UTC",
    )

    actual_dates = pd.DatetimeIndex(df["datetime_utc"])

    missing_dates = expected_dates.difference(actual_dates)
    unexpected_dates = actual_dates.difference(expected_dates)

    checks = {
        "Expected row count": len(df) == len(expected_dates),

        "No missing values": not df.isna().any().any(),

        "No duplicate timestamps":
            not df["datetime_utc"].duplicated().any(),

        "Chronological order":
            df["datetime_utc"].is_monotonic_increasing,

        "No missing timestamps": len(missing_dates) == 0,

        "No unexpected timestamps": len(unexpected_dates) == 0,

        "Valid temperature":
            df["temperature_2m"].between(-50, 60).all(),

        "Valid humidity":
            df["relative_humidity_2m"].between(0, 100).all(),

        "Valid atmospheric pressure":
            df["surface_pressure"].between(800, 1100).all(),

        "Valid precipitation":
            df["precipitation"].ge(0).all(),

        "Valid cloud cover":
            df["cloud_cover"].between(0, 100).all(),

        "Valid wind speed":
            df["wind_speed_10m"].ge(0).all(),

        "Valid solar radiation":
            df["shortwave_radiation"].ge(0).all(),
    }

    print("\n--- DATA VALIDATION ---\n")

    for name, result in checks.items():
        status = "PASS" if result else "FAIL"
        print(f"[{status}] {name}")

    passed = sum(checks.values())

    print(f"\nChecks passed: {passed}/{len(checks)}")
    print(f"Missing timestamps: {len(missing_dates)}")
    print(f"Unexpected timestamps: {len(unexpected_dates)}")

    print("\n--- DESCRIPTIVE STATISTICS ---")
    print(df.describe().round(2).to_string())

    return all(checks.values())


if __name__ == "__main__":

    df = pd.read_csv(DATA_PATH)

    is_valid = validate_weather_data(df)

    if is_valid:
        print("\nDataset validation completed successfully.")
    else:
        raise ValueError("Dataset validation failed.")
