
from pathlib import Path
from time import perf_counter

import pandas as pd

from xgboost import XGBRegressor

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
    / "xgboost.ubj"
)

RESULTS_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "xgboost_validation.csv"
)

RANDOM_STATE = 42


def train_xgboost(
    X_train,
    y_train,
    X_validation,
    y_validation,
):

    model = XGBRegressor(
        objective="reg:squarederror",
        n_estimators=1000,
        max_depth=8,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        tree_method="hist",
        eval_metric="mae",
        early_stopping_rounds=50,
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )

    print("\nTraining XGBoost...")

    start_time = perf_counter()

    model.fit(
        X_train,
        y_train,
        eval_set=[
            (X_validation, y_validation)
        ],
        verbose=50,
    )

    training_time = perf_counter() - start_time

    print(
        f"\nTraining time: {training_time:.2f} seconds"
    )

    print(
        f"Best iteration: {model.best_iteration + 1}"
    )

    print(
        f"Best validation MAE: {model.best_score:.4f}"
    )

    return model


def evaluate_model(
    model,
    validation,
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

    print("\n--- XGBOOST VALIDATION ---")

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

    horizon_results = pd.DataFrame(
        horizon_results
    )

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

    print(f"Training rows: {len(train):,}")

    print(f"Validation rows: {len(validation):,}")

    X_train, y_train = prepare_xy(train)

    X_validation, y_validation = prepare_xy(
        validation
    )

    print(f"Training shape: {X_train.shape}")

    model = train_xgboost(
        X_train,
        y_train,
        X_validation,
        y_validation,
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

    model.save_model(MODEL_PATH)

    model_size_mb = (
        MODEL_PATH.stat().st_size / (1024 ** 2)
    )

    print("\n--- MODEL EXPORT ---")

    print(f"Model saved to: {MODEL_PATH}")

    print(f"Model size: {model_size_mb:.2f} MB")

    print(f"Validation predictions: {RESULTS_PATH}")

    print("\nXGBoost training completed successfully.")
