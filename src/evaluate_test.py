
import pandas as pd

from dataset_split import (
    DATA_PATH,
    split_dataset,
)

from feature_engineering import RAW_DATA_PATH

from model_comparison import (
    RESULTS_DIR,
    load_models,
    generate_predictions,
    compare_models,
)


if __name__ == "__main__":

    print("Loading final test dataset...")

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

    print(f"Test rows: {len(test):,}")

    print(
        f"Test start: "
        f"{test['origin_datetime_utc'].min()}"
    )

    print(
        f"Test end: "
        f"{test['target_datetime_utc'].max()}"
    )

    random_forest, xgboost = load_models()

    predictions = generate_predictions(
        test,
        historical_weather,
        random_forest,
        xgboost,
    )

    global_results, horizon_results = compare_models(
        test,
        predictions,
    )

    print("\n--- FINAL TEST RESULTS ---\n")

    print(
        global_results.round(4).to_string(index=False)
    )

    print("\n--- TEST MAE BY HORIZON ---\n")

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

    # Compare validation and test performance

    validation_metrics = pd.read_csv(
        RESULTS_DIR / "validation_metrics.csv"
    )

    comparison = validation_metrics[
        ["model", "mae"]
    ].merge(
        global_results[["model", "mae"]],
        on="model",
        suffixes=("_validation", "_test"),
    )

    comparison["mae_change"] = (
        comparison["mae_test"]
        - comparison["mae_validation"]
    )

    comparison["mae_change_pct"] = (
        comparison["mae_change"]
        / comparison["mae_validation"]
        * 100
    )

    print("\n--- VALIDATION VS TEST ---\n")

    print(
        comparison.round(4).to_string(index=False)
    )

    # Export final evaluation metrics

    global_results.to_csv(
        RESULTS_DIR / "test_metrics.csv",
        index=False,
    )

    horizon_results.to_csv(
        RESULTS_DIR / "test_metrics_by_horizon.csv",
        index=False,
    )

    comparison.to_csv(
        RESULTS_DIR / "validation_test_comparison.csv",
        index=False,
    )

    # Export test predictions

    evaluation = test[
        [
            "origin_datetime_utc",
            "target_datetime_utc",
            "horizon_hours",
            "target_temperature",
        ]
    ].copy()

    prediction_columns = {
        "Persistence": "persistence_prediction",
        "Seasonal Naive": "seasonal_naive_prediction",
        "Random Forest": "random_forest_prediction",
        "XGBoost": "xgboost_prediction",
    }

    for model_name, y_pred in predictions.items():

        evaluation[
            prediction_columns[model_name]
        ] = y_pred

    evaluation.to_parquet(
        RESULTS_DIR / "test_predictions.parquet",
        index=False,
    )

    print("\n--- EXPORTED FILES ---")

    print("test_metrics.csv")
    print("test_metrics_by_horizon.csv")
    print("validation_test_comparison.csv")
    print("test_predictions.parquet")

    print("\nFinal test evaluation completed successfully.")
