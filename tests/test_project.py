from __future__ import annotations

import json
import sqlite3
import sys
import unittest
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.preprocessing import MODEL_FEATURES, SNAPSHOT_YEAR, build_preprocessor, make_prediction_row


class UsedCarProjectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.data = pd.read_csv(ROOT / "data" / "processed" / "used_cars_clean.csv")
        cls.metrics = pd.read_csv(ROOT / "data" / "processed" / "model_metrics.csv")
        cls.bundle = joblib.load(ROOT / "models" / "price_model.pkl")

    def test_clean_data_has_expected_quality(self) -> None:
        self.assertGreater(len(self.data), 40_000)
        self.assertFalse(self.data[MODEL_FEATURES + ["price_eur"]].isna().any().any())
        self.assertTrue(self.data["price_eur"].between(1_500, 180_000).all())
        self.assertTrue((self.data["vehicle_age"] == SNAPSHOT_YEAR - self.data["year"]).all())

    def test_preprocessor_is_unfitted_before_training(self) -> None:
        preprocessor = build_preprocessor()
        self.assertFalse(hasattr(preprocessor, "transformers_"))

    def test_all_requested_models_are_compared(self) -> None:
        self.assertEqual(
            set(self.metrics["model"]),
            {"Dummy Regressor", "Linear Regression", "Random Forest", "XGBoost"},
        )
        self.assertTrue((self.metrics["mae_eur"] > 0).all())
        self.assertTrue((self.metrics["rmse_eur"] >= self.metrics["mae_eur"]).all())

    def test_saved_model_predicts_a_plausible_price(self) -> None:
        row = make_prediction_row(
            brand="BMW",
            model="3 Series",
            year=2019,
            mileage_km=75_000,
            fuel_type="Diesel",
            transmission="Automatic",
            horsepower=190,
        )
        predicted = float(self.bundle["pipeline"].predict(row)[0])
        self.assertGreater(predicted, 1_500)
        self.assertLess(predicted, 180_000)

    def test_pipeline_metadata_documents_leakage_control(self) -> None:
        metadata = json.loads((ROOT / "models" / "model_metadata.json").read_text(encoding="utf-8"))
        self.assertTrue(metadata["split_before_learned_preprocessing"])
        self.assertEqual(metadata["training_rows"] + metadata["test_rows"], len(self.data))

    def test_sqlite_contains_analysis_tables(self) -> None:
        with sqlite3.connect(ROOT / "data" / "processed" / "used_cars.sqlite") as connection:
            tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        self.assertTrue({"vehicle_listings", "model_results", "brand_value_retention"}.issubset(tables))


if __name__ == "__main__":
    unittest.main()

