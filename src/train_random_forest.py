
from pathlib import Path
from time import perf_counter

import joblib
import pandas as pd

from sklearn.ensemble import RandomForestRegressor

from dataset_split import (
    DATA_PATH,
    split_dataset,
    prepare_xy,
)
from metrics import calculate_metrics


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "random_forest.joblib"
)

RESULTS_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "random_forest_validation.csv"
)

RANDOM_STATE = 42

TRAINING_FRACTION = 0.25


def sample_training_data(
    train: pd.DataFrame,
) -> pd.DataFrame:

    origins = (
        train["origin_datetime_utc"]
        .drop_duplicates()
    )

    sampled_origins = origins.sample(
        frac=TRAINING_FRACTION,
        random_state=RANDOM_STATE,
    )

    return train[
        train["origin_datetime_utc"].isin(sampled_origins)
    ].copy()


def train_random_forest(X_train, y_train):

    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=16,
        min_samples_leaf=5,
        max_features=0.8,
        n_jobs=-1,
        random_state=RANDOM_STATE,
        verbose=1,
    )

    print("\nTraining Random Forest...")

    start_time = perf_counter()

    model.fit(X_train, y_train)

    training_time = perf_counter() - start_time

    print(
        f"\nTraining time: {training_time:.2f} seconds"
    )

    return model


def evaluate_model(
    model,
    validation: pd.DataFrame,
    X_validation,
    y_validation,
):

    print("\nGenerating validation predictions...")

    start_time = perf_counter()

    predictions = model.predict(X_validation)

    prediction_time = perf_counter() - start_time

    print(
        f"Prediction time: {prediction_time:.2f} seconds"
    )

    results = calculate_metrics(
        y_validation,
        predictions,
    )

    print("\n--- RANDOM FOREST VALIDATION ---")

    for name, value in results.items():
        print(f"{name.upper()}: {value:.4f}")

    evaluation = validation[
        [
            "origin_datetime_utc",
            "target_datetime_utc",
            "horizon_hours",
            "target_temperature",
        ]
    ].copy()

    evaluation["predicted_temperature"] = predictions

    evaluation["absolute_error"] = (
        evaluation["predicted_temperature"]
        - evaluation["target_temperature"]
    ).abs()

    print("\n--- PERFORMANCE BY HORIZON ---")

    horizon_results = []

    for horizon in [1, 3, 6, 12, 18, 24]:

        subset = evaluation[
            evaluation["horizon_hours"] == horizon
        ]

        metrics = calculate_metrics(
            subset["target_temperature"],
            subset["predicted_temperature"],
        )

        horizon_results.append({
            "horizon_hours": horizon,
            **metrics,
        })

    horizon_results = pd.DataFrame(horizon_results)

    print(
        horizon_results.round(4).to_string(index=False)
    )

    evaluation.to_csv(
        RESULTS_PATH,
        index=False,
    )

    return results


def show_feature_importance(
    model,
    feature_columns,
):

    importance = pd.DataFrame({
        "feature": feature_columns,
        "importance": model.feature_importances_,
    })

    importance = importance.sort_values(
        "importance",
        ascending=False,
    )

    print("\n--- TOP 15 FEATURES ---")

    print(
        importance.head(15)
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":

    print("Loading supervised dataset...")

    dataset = pd.read_parquet(DATA_PATH)

    train, validation, test = split_dataset(dataset)

    print(f"Full training rows: {len(train):,}")

    sampled_train = sample_training_data(train)

    print(
        f"Sampled training rows: {len(sampled_train):,}"
    )

    print(f"Validation rows: {len(validation):,}")

    X_train, y_train = prepare_xy(sampled_train)

    X_validation, y_validation = prepare_xy(validation)

    print(f"Training shape: {X_train.shape}")

    model = train_random_forest(
        X_train,
        y_train,
    )

    evaluate_model(
        model,
        validation,
        X_validation,
        y_validation,
    )

    show_feature_importance(
        model,
        X_train.columns,
    )

    MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    joblib.dump(
        model,
        MODEL_PATH,
        compress=3,
    )

    model_size_mb = (
        MODEL_PATH.stat().st_size / (1024 ** 2)
    )

    print("\n--- MODEL EXPORT ---")

    print(f"Model saved to: {MODEL_PATH}")
    print(f"Model size: {model_size_mb:.2f} MB")
    print(f"Validation predictions: {RESULTS_PATH}")

    print("\nRandom Forest training completed successfully.")
