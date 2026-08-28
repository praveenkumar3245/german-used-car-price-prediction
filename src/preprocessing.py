"""Cleaning and leakage-safe preprocessing utilities for used-car listings."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SNAPSHOT_YEAR = 2023
TARGET = "price_eur"
CATEGORICAL_FEATURES = ["brand", "model", "fuel_type", "transmission"]
NUMERIC_FEATURES = ["horsepower", "vehicle_age", "mileage_km", "km_per_year"]
MODEL_FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES

BRAND_DISPLAY = {
    "bmw": "BMW",
    "ds-automobiles": "DS Automobiles",
    "mercedes-benz": "Mercedes-Benz",
    "mini": "MINI",
    "mg": "MG",
    "seat": "SEAT",
    "smart": "smart",
    "volkswagen": "Volkswagen",
}

VALID_FUELS = {
    "Petrol",
    "Diesel",
    "Hybrid",
    "Electric",
    "LPG",
    "CNG",
    "Diesel Hybrid",
    "Hydrogen",
    "Ethanol",
}
VALID_TRANSMISSIONS = {"Automatic", "Manual", "Semi-automatic"}


def _display_brand(value: object) -> str:
    slug = str(value).strip().lower()
    return BRAND_DISPLAY.get(slug, slug.replace("-", " ").title())


def _clean_model(model: object, brand: str) -> str:
    value = re.sub(r"\s+", " ", str(model)).strip()
    prefix = re.compile(rf"^{re.escape(brand)}\s+", flags=re.IGNORECASE)
    stripped = prefix.sub("", value).strip()
    return stripped or value


def load_and_clean_data(path: str | Path) -> tuple[pd.DataFrame, dict[str, int]]:
    """Load raw listings, normalize fields, filter implausible rows and add features.

    Feature engineering here is deterministic and does not learn population values.
    Learned preprocessing (imputation, scaling and category vocabulary) remains inside
    the scikit-learn pipeline and is fitted only after the train/test split.
    """
    raw = pd.read_csv(path, low_memory=False)
    input_rows = len(raw)

    aliases = {
        "price_in_euro": "price_eur",
        "power_ps": "horsepower",
        "transmission_type": "transmission",
        "mileage_in_km": "mileage_km",
        "gear": "transmission",
        "hp": "horsepower",
        "price": "price_eur",
        "mileage": "mileage_km",
    }
    frame = raw.rename(columns=aliases).copy()

    required = {
        "brand",
        "model",
        "year",
        "price_eur",
        "horsepower",
        "transmission",
        "fuel_type",
        "mileage_km",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Raw dataset is missing required columns: {sorted(missing)}")

    for column in ["year", "price_eur", "horsepower", "mileage_km"]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    frame["brand"] = frame["brand"].map(_display_brand)
    frame["model"] = [
        _clean_model(model, brand)
        for model, brand in zip(frame["model"], frame["brand"], strict=False)
    ]
    frame["fuel_type"] = frame["fuel_type"].astype(str).str.strip()
    frame.loc[~frame["fuel_type"].isin(VALID_FUELS), "fuel_type"] = "Other"
    frame["transmission"] = frame["transmission"].astype(str).str.strip()
    frame.loc[
        ~frame["transmission"].isin(VALID_TRANSMISSIONS), "transmission"
    ] = "Other"

    complete = frame.dropna(
        subset=["brand", "model", "year", "price_eur", "horsepower", "mileage_km"]
    ).copy()
    after_missing = len(complete)

    plausible = complete.loc[
        complete["year"].between(1995, SNAPSHOT_YEAR)
        & complete["price_eur"].between(1_500, 180_000)
        & complete["horsepower"].between(45, 600)
        & complete["mileage_km"].between(0, 400_000)
    ].copy()
    after_outliers = len(plausible)

    plausible["year"] = plausible["year"].astype(int)
    plausible["horsepower"] = plausible["horsepower"].astype(float)
    plausible["mileage_km"] = plausible["mileage_km"].astype(float)
    plausible["price_eur"] = plausible["price_eur"].astype(float)
    plausible["vehicle_age"] = SNAPSHOT_YEAR - plausible["year"]
    age_denominator = plausible["vehicle_age"].clip(lower=1)
    plausible["km_per_year"] = plausible["mileage_km"] / age_denominator

    dedupe_columns = MODEL_FEATURES + [TARGET]
    plausible = plausible.drop_duplicates(subset=dedupe_columns).reset_index(drop=True)
    plausible.insert(0, "listing_id", np.arange(1, len(plausible) + 1))

    audit = {
        "input_rows": input_rows,
        "rows_after_missing_values": after_missing,
        "rows_after_outlier_filters": after_outliers,
        "output_rows": len(plausible),
        "duplicates_removed": after_outliers - len(plausible),
    }
    keep = ["listing_id", "year", TARGET] + MODEL_FEATURES
    return plausible[keep], audit


def build_preprocessor(min_category_frequency: int = 10) -> ColumnTransformer:
    """Return an unfitted transformer suitable for use inside a model Pipeline."""
    numeric = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "one_hot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    min_frequency=min_category_frequency,
                    sparse_output=True,
                ),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric, NUMERIC_FEATURES),
            ("categorical", categorical, CATEGORICAL_FEATURES),
        ]
    )


def make_prediction_row(
    *,
    brand: str,
    model: str,
    year: int,
    mileage_km: float,
    fuel_type: str,
    transmission: str,
    horsepower: float,
) -> pd.DataFrame:
    """Build one model-ready row using the training snapshot convention."""
    vehicle_age = SNAPSHOT_YEAR - int(year)
    km_per_year = float(mileage_km) / max(vehicle_age, 1)
    return pd.DataFrame(
        [
            {
                "brand": brand,
                "model": model,
                "fuel_type": fuel_type,
                "transmission": transmission,
                "horsepower": float(horsepower),
                "vehicle_age": vehicle_age,
                "mileage_km": float(mileage_km),
                "km_per_year": km_per_year,
            }
        ]
    )[MODEL_FEATURES]

