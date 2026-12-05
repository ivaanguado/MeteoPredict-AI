
import sys
import unittest

from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0,
    str(PROJECT_ROOT / "src"),
)


from forecast import (
    build_forecast_features,
    generate_forecast,
)

from model_comparison import load_models

from feature_engineering import RAW_DATA_PATH


class TestForecast(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        weather = pd.read_csv(
            RAW_DATA_PATH,
            parse_dates=["datetime_utc"],
        )

        weather["datetime_utc"] = pd.to_datetime(
            weather["datetime_utc"],
            utc=True,
        )

        # Fixed historical snapshot for reproducible testing
        cls.history = weather.iloc[-264:-24].copy()

        # Historical values used only as a mock external forecast
        cls.external_forecast = weather.tail(24).copy()

        cls.random_forest, cls.xgboost = load_models()

    def predict(self, horizon):

        return generate_forecast(
            history=self.history,
            open_meteo_forecast=self.external_forecast,
            random_forest=self.random_forest,
            xgboost=self.xgboost,
            horizon=horizon,
        )

    def test_feature_count(self):

        features = build_forecast_features(
            self.history,
            horizon=24,
        )

        self.assertEqual(len(features), 24)

        self.assertEqual(
            len(
                features.drop(
                    columns=[
                        "origin_datetime_utc",
                        "target_datetime_utc",
                    ]
                ).columns
            ),
            31,
        )

    def test_forecast_horizons(self):

        for horizon in [1, 6, 12, 24]:

            with self.subTest(horizon=horizon):

                result = self.predict(horizon)

                self.assertEqual(len(result), horizon)

                self.assertFalse(
                    result.isna().any().any()
                )

    def test_invalid_horizons(self):

        for horizon in [0, -1, 25]:

            with self.subTest(horizon=horizon):

                with self.assertRaises(ValueError):

                    build_forecast_features(
                        self.history,
                        horizon=horizon,
                    )

    def test_target_timestamps(self):

        result = self.predict(24)

        expected = pd.date_range(
            start=(
                self.history["datetime_utc"].iloc[-1]
                + pd.Timedelta(hours=1)
            ),
            periods=24,
            freq="h",
        )

        actual = pd.DatetimeIndex(
            result["target_datetime_utc"]
        )

        self.assertTrue(actual.equals(expected))

    def test_forecast_consistency(self):

        full_forecast = self.predict(24)

        short_forecast = self.predict(6)

        prediction_columns = [
            "xgboost_prediction",
            "random_forest_prediction",
            "persistence_prediction",
            "seasonal_naive_prediction",
            "open_meteo_prediction",
        ]

        np.testing.assert_allclose(
            full_forecast[prediction_columns]
            .head(6)
            .to_numpy(),

            short_forecast[prediction_columns]
            .to_numpy(),

            rtol=1e-5,
            atol=1e-5,
        )

    def test_baselines_at_24_hours(self):

        result = self.predict(24)

        last_prediction = result.iloc[-1]

        self.assertAlmostEqual(
            last_prediction["persistence_prediction"],
            last_prediction["seasonal_naive_prediction"],
            places=5,
        )

    def test_insufficient_history(self):

        with self.assertRaises(ValueError):

            build_forecast_features(
                self.history.tail(100),
                horizon=24,
            )


if __name__ == "__main__":

    unittest.main()
