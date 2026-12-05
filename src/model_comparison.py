
from pathlib import Path

import joblib
import pandas as pd

from xgboost import XGBRegressor

from dataset_split import (
    DATA_PATH,
    split_dataset,
    prepare_xy,
)

from feature_engineering import RAW_DATA_PATH

from baselines import (
    persistence_predict,
    seasonal_naive_predict,
)

from metrics import calculate_metrics


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODELS_DIR = PROJECT_ROOT / "models"

RESULTS_DIR = PROJECT_ROOT / "data" / "processed"


def load_models():

    random_forest = joblib.load(
        MODELS_DIR / "random_forest.joblib"
    )

    random_forest.set_params(verbose=0)

    xgboost = XGBRegressor()

    xgboost.load_model(
        MODELS_DIR / "xgboost.ubj"
    )

    return random_forest, xgboost


def generate_predictions(
    dataset,
    historical_weather,
    random_forest,
    xgboost,
):

    X, y = prepare_xy(dataset)

    return {
        "Persistence": persistence_predict(dataset),

        "Seasonal Naive": seasonal_naive_predict(
            dataset,
            historical_weather,
        ),

        "Random Forest": random_forest.predict(X),

        "XGBoost": xgboost.predict(X),
    }


def compare_models(
    dataset,
    predictions,
):

    global_results = []
    horizon_results = []

    for model_name, y_pred in predictions.items():

        metrics = calculate_metrics(
            dataset["target_temperature"],
            y_pred,
        )

        global_results.append({
            "model": model_name,
            **metrics,
        })

        for horizon in range(1, 25):

            mask = (
                dataset["horizon_hours"] == horizon
            ).to_numpy()

            metrics = calculate_metrics(
                dataset.loc[
                    mask,
                    "target_temperature",
                ],
                y_pred[mask],
            )

            horizon_results.append({
                "model": model_name,
                "horizon_hours": horizon,
                **metrics,
            })

    global_results = pd.DataFrame(
        global_results
    ).sort_values("mae")

    horizon_results = pd.DataFrame(
        horizon_results
    )

    return global_results, horizon_results


def export_feature_importance(
    random_forest,
    xgboost,
    feature_columns,
):

    importance = pd.DataFrame({
        "feature": feature_columns,

        "random_forest_importance":
            random_forest.feature_importances_,

        "xgboost_importance":
            xgboost.feature_importances_,
    })

    importance.to_csv(
        RESULTS_DIR / "feature_importance.csv",
        index=False,
    )


if __name__ == "__main__":

    print("Loading data and models...")

    dataset = pd.read_parquet(DATA_PATH)

    historical_weather = pd.read_csv(
        RAW_DATA_PATH,
        parse_dates=["datetime_utc"],
    )

    historical_weather["datetime_utc"] = pd.to_datetime(
        historical_weather["datetime_utc"],
        utc=True,
    )

    train, validation, test = split_dataset(dataset)

    random_forest, xgboost = load_models()

    predictions = generate_predictions(
        validation,
        historical_weather,
        random_forest,
        xgboost,
    )

    global_results, horizon_results = compare_models(
        validation,
        predictions,
    )

    print("\n--- GLOBAL VALIDATION COMPARISON ---\n")

    print(
        global_results.round(4).to_string(index=False)
    )

    print("\n--- MAE BY HORIZON ---\n")

    mae_comparison = horizon_results.pivot(
        index="horizon_hours",
        columns="model",
        values="mae",
    )

    mae_comparison["best_model"] = (
        mae_comparison.idxmin(axis=1)
    )

    print(
        mae_comparison.round(4).to_string()
    )

    print("\n--- HORIZONS WON BY MODEL ---\n")

    print(
        mae_comparison["best_model"].value_counts()
    )

    global_results.to_csv(
        RESULTS_DIR / "validation_metrics.csv",
        index=False,
    )

    horizon_results.to_csv(
        RESULTS_DIR / "validation_metrics_by_horizon.csv",
        index=False,
    )

    X_validation, _ = prepare_xy(validation)

    export_feature_importance(
        random_forest,
        xgboost,
        X_validation.columns,
    )

    print("\n--- EXPORTED FILES ---")

    print("validation_metrics.csv")
    print("validation_metrics_by_horizon.csv")
    print("feature_importance.csv")

    print("\nModel comparison completed successfully.")
