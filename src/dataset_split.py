from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "weather_features.parquet"
)

VALIDATION_START = pd.Timestamp(
    "2024-01-01",
    tz="UTC",
)

TEST_START = pd.Timestamp(
    "2025-01-01",
    tz="UTC",
)

METADATA_COLUMNS = [
    "origin_datetime_utc",
    "target_datetime_utc",
    "target_temperature",
]

TARGET_COLUMN = "target_temperature"


def split_dataset(df: pd.DataFrame):

    origin = df["origin_datetime_utc"]
    target = df["target_datetime_utc"]

    train = df[
        (origin < VALIDATION_START)
        & (target < VALIDATION_START)
    ].copy()

    validation = df[
        (origin >= VALIDATION_START)
        & (target < TEST_START)
    ].copy()

    test = df[
        origin >= TEST_START
    ].copy()

    return train, validation, test


def get_feature_columns(df: pd.DataFrame):

    return [
        column
        for column in df.columns
        if column not in METADATA_COLUMNS
    ]


def prepare_xy(df: pd.DataFrame):

    feature_columns = get_feature_columns(df)

    X = df[feature_columns].astype("float32")
    y = df[TARGET_COLUMN].astype("float32")

    return X, y


def print_dataset_summary(
    name: str,
    df: pd.DataFrame,
):

    print(f"\n--- {name.upper()} ---")

    print(f"Rows: {len(df):,}")

    print(
        f"Origin start: "
        f"{df['origin_datetime_utc'].min()}"
    )

    print(
        f"Origin end: "
        f"{df['origin_datetime_utc'].max()}"
    )

    print(
        f"Target start: "
        f"{df['target_datetime_utc'].min()}"
    )

    print(
        f"Target end: "
        f"{df['target_datetime_utc'].max()}"
    )

    print(
        f"Horizons: "
        f"{df['horizon_hours'].nunique()}"
    )


if __name__ == "__main__":

    df = pd.read_parquet(DATA_PATH)

    train, validation, test = split_dataset(df)

    print_dataset_summary("Training", train)
    print_dataset_summary("Validation", validation)
    print_dataset_summary("Test", test)

    excluded_rows = (
        len(df)
        - len(train)
        - len(validation)
        - len(test)
    )

    print("\n--- SPLIT VALIDATION ---")

    print(f"Original rows: {len(df):,}")
    print(f"Excluded boundary rows: {excluded_rows}")

    assert (
        train["target_datetime_utc"].max()
        < validation["origin_datetime_utc"].min()
    )

    assert (
        validation["target_datetime_utc"].max()
        < test["origin_datetime_utc"].min()
    )

    print("[PASS] No temporal overlap between datasets")

    X_train, y_train = prepare_xy(train)

    print(f"\nX_train shape: {X_train.shape}")
    print(f"y_train shape: {y_train.shape}")

    print("\nDataset split completed successfully.")