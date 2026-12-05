
import pandas as pd

from dataset_split import DATA_PATH, split_dataset
from feature_engineering import RAW_DATA_PATH
from metrics import calculate_metrics


def persistence_predict(df: pd.DataFrame):

    return df["temperature_current"].to_numpy()


def seasonal_naive_predict(
    df: pd.DataFrame,
    historical_weather: pd.DataFrame,
):

    temperature_history = (
        historical_weather
        .set_index("datetime_utc")["temperature_2m"]
    )

    reference_dates = (
        df["target_datetime_utc"]
        - pd.Timedelta(hours=24)
    )

    if (reference_dates > df["origin_datetime_utc"]).any():
        raise ValueError(
            "Seasonal baseline contains future information."
        )

    predictions = reference_dates.map(temperature_history)

    if predictions.isna().any():
        raise ValueError(
            "Missing historical temperatures."
        )

    return predictions.to_numpy()


def evaluate_baselines(
    df: pd.DataFrame,
    historical_weather: pd.DataFrame,
):

    results = []

    predictions = {
        "Persistence": persistence_predict(df),
        "Seasonal Naive": seasonal_naive_predict(
            df,
            historical_weather,
        ),
    }

    for model_name, y_pred in predictions.items():

        metrics = calculate_metrics(
            df["target_temperature"],
            y_pred,
        )

        results.append({
            "model": model_name,
            **metrics,
        })

    return pd.DataFrame(results)


if __name__ == "__main__":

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

    print("\n--- BASELINE VALIDATION RESULTS ---\n")

    results = evaluate_baselines(
        validation,
        historical_weather,
    )

    print(results.round(4).to_string(index=False))

    print("\n--- PERFORMANCE BY HORIZON ---\n")

    horizon_results = []

    for horizon in [1, 3, 6, 12, 18, 24]:

        subset = validation[
            validation["horizon_hours"] == horizon
        ]

        metrics = evaluate_baselines(
            subset,
            historical_weather,
        )

        metrics.insert(
            0,
            "horizon_hours",
            horizon,
        )

        horizon_results.append(metrics)

    horizon_results = pd.concat(
        horizon_results,
        ignore_index=True,
    )

    print(
        horizon_results.round(4).to_string(index=False)
    )

    print("\nBaseline evaluation completed successfully.")
