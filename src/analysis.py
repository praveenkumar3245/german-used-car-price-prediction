"""Descriptive market analysis, business insights and SQLite exports."""

from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / ".matplotlib"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _safe_pct_change(new: float, old: float) -> float:
    return (new / old - 1.0) * 100 if old else float("nan")


def build_market_tables(data: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Create transparent descriptive tables used by SQL, README and the app."""
    brand_counts = data["brand"].value_counts()
    eligible_brands = brand_counts[brand_counts >= 120].index
    brand_data = data[data["brand"].isin(eligible_brands)]

    recent = (
        brand_data[brand_data["vehicle_age"].between(0, 3)]
        .groupby("brand")["price_eur"]
        .median()
        .rename("median_price_age_0_3")
    )
    mature = (
        brand_data[brand_data["vehicle_age"].between(7, 10)]
        .groupby("brand")["price_eur"]
        .median()
        .rename("median_price_age_7_10")
    )
    retention = pd.concat([recent, mature], axis=1).dropna()
    retention["retention_index"] = (
        retention["median_price_age_7_10"] / retention["median_price_age_0_3"]
    )
    retention["listing_count"] = brand_data.groupby("brand").size()
    retention = retention.reset_index().sort_values("retention_index", ascending=False)

    mileage_bands = pd.cut(
        data["mileage_km"],
        bins=[-1, 25_000, 75_000, 125_000, 200_000, np.inf],
        labels=["0–25k", "25–75k", "75–125k", "125–200k", "200k+"],
    )
    mileage = (
        data.assign(mileage_band=mileage_bands)
        .groupby("mileage_band", observed=True)
        .agg(
            listings=("listing_id", "size"),
            median_price_eur=("price_eur", "median"),
            median_age_years=("vehicle_age", "median"),
        )
        .reset_index()
    )

    fuel = (
        data.groupby("fuel_type")
        .agg(
            listings=("listing_id", "size"),
            median_price_eur=("price_eur", "median"),
            median_age_years=("vehicle_age", "median"),
            median_horsepower=("horsepower", "median"),
        )
        .reset_index()
        .sort_values("listings", ascending=False)
    )

    transmission = (
        data.groupby("transmission")
        .agg(
            listings=("listing_id", "size"),
            median_price_eur=("price_eur", "median"),
            median_age_years=("vehicle_age", "median"),
            median_horsepower=("horsepower", "median"),
        )
        .reset_index()
        .sort_values("listings", ascending=False)
    )

    age = (
        data[data["vehicle_age"].between(0, 20)]
        .groupby("vehicle_age")
        .agg(listings=("listing_id", "size"), median_price_eur=("price_eur", "median"))
        .reset_index()
    )
    return {
        "brand_value_retention": retention,
        "mileage_analysis": mileage,
        "fuel_analysis": fuel,
        "transmission_analysis": transmission,
        "age_depreciation": age,
    }


def derive_business_insights(
    tables: dict[str, pd.DataFrame], feature_importance: pd.DataFrame
) -> list[dict[str, str]]:
    """Turn measured descriptive patterns into interview-ready recommendations."""
    retention = tables["brand_value_retention"]
    fuel = tables["fuel_analysis"].set_index("fuel_type")
    transmission = tables["transmission_analysis"].set_index("transmission")
    mileage = tables["mileage_analysis"].set_index("mileage_band")

    leader = retention.iloc[0]
    auto = float(transmission.loc["Automatic", "median_price_eur"])
    manual = float(transmission.loc["Manual", "median_price_eur"])
    automatic_premium = _safe_pct_change(auto, manual)
    petrol = float(fuel.loc["Petrol", "median_price_eur"])
    diesel = float(fuel.loc["Diesel", "median_price_eur"])
    diesel_gap = _safe_pct_change(diesel, petrol)
    low_km = float(mileage.loc["0–25k", "median_price_eur"])
    high_km = float(mileage.loc["125–200k", "median_price_eur"])
    mileage_discount = (1 - high_km / low_km) * 100
    top_feature = str(feature_importance.iloc[0]["feature"])

    return [
        {
            "finding": (
                f"{leader['brand']} leads the descriptive retention index: its median "
                f"7–10-year listing price is {leader['retention_index']:.0%} of its "
                "0–3-year median."
            ),
            "recommendation": (
                "Use the result to shortlist brands for resale-focused inventory, then "
                "validate within comparable model and equipment groups before purchasing."
            ),
            "caveat": "This index is descriptive and can be affected by each brand's model mix.",
        },
        {
            "finding": (
                f"Automatic listings show a {automatic_premium:.1f}% higher median asking "
                "price than manual listings."
            ),
            "recommendation": (
                "Treat transmission as a pricing and merchandising signal; compare predicted "
                "premiums within the same model rather than applying a flat markup."
            ),
            "caveat": "Automatic cars in this sample are newer and more powerful on average.",
        },
        {
            "finding": (
                f"Diesel's median asking price is {diesel_gap:+.1f}% versus petrol in the "
                "cleaned market sample."
            ),
            "recommendation": (
                "Segment fuel comparisons by age, power and mileage before using them in a "
                "buying decision; use the trained model for adjusted estimates."
            ),
            "caveat": "Fuel-group medians do not isolate a causal fuel premium.",
        },
        {
            "finding": (
                f"Listings with 125–200k km have a {mileage_discount:.1f}% lower median "
                "asking price than listings below 25k km."
            ),
            "recommendation": (
                "Surface annual mileage alongside total mileage so unusually intensive use "
                "is visible in appraisal and negotiation workflows."
            ),
            "caveat": "Mileage bands also differ in vehicle age and model composition.",
        },
        {
            "finding": f"{top_feature.replace('_', ' ').title()} is the largest aggregated XGBoost importance group.",
            "recommendation": (
                "Prioritize accurate capture of this field in listing forms and monitor it "
                "for data drift because it has the strongest model influence."
            ),
            "caveat": "Feature importance measures predictive contribution, not causality.",
        },
    ]


def save_market_outputs(
    data: pd.DataFrame,
    metrics: pd.DataFrame,
    feature_importance: pd.DataFrame,
    *,
    processed_dir: str | Path,
    image_dir: str | Path,
) -> list[dict[str, str]]:
    processed_dir = Path(processed_dir)
    image_dir = Path(image_dir)
    tables = build_market_tables(data)
    for name, table in tables.items():
        table.to_csv(processed_dir / f"{name}.csv", index=False)

    insights = derive_business_insights(tables, feature_importance)
    (processed_dir / "business_insights.json").write_text(
        json.dumps(insights, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    database = processed_dir / "used_cars.sqlite"
    with sqlite3.connect(database) as connection:
        data.to_sql("vehicle_listings", connection, if_exists="replace", index=False)
        metrics.to_sql("model_results", connection, if_exists="replace", index=False)
        feature_importance.to_sql(
            "feature_importance", connection, if_exists="replace", index=False
        )
        for name, table in tables.items():
            table.to_sql(name, connection, if_exists="replace", index=False)

    _save_charts(data, metrics, tables, image_dir)
    return insights


def _save_charts(
    data: pd.DataFrame,
    metrics: pd.DataFrame,
    tables: dict[str, pd.DataFrame],
    image_dir: Path,
) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    top_brands = data["brand"].value_counts().head(12).index
    brand_prices = (
        data[data["brand"].isin(top_brands)]
        .groupby("brand")["price_eur"]
        .median()
        .sort_values()
    )
    axes[0, 0].barh(brand_prices.index, brand_prices.values, color="#1f9d8a")
    axes[0, 0].set_title("Median asking price — high-volume brands", loc="left", weight="bold")
    axes[0, 0].set_xlabel("EUR")

    age = tables["age_depreciation"]
    axes[0, 1].plot(age["vehicle_age"], age["median_price_eur"], color="#f59e0b", linewidth=2.5)
    axes[0, 1].set_title("Median price by vehicle age", loc="left", weight="bold")
    axes[0, 1].set_xlabel("Vehicle age at June 2023 snapshot")
    axes[0, 1].set_ylabel("Median asking price (EUR)")

    sample = data.sample(min(7_500, len(data)), random_state=42)
    axes[1, 0].scatter(
        sample["mileage_km"], sample["price_eur"], s=7, alpha=0.18, color="#2563eb"
    )
    axes[1, 0].set_title("Mileage and asking price", loc="left", weight="bold")
    axes[1, 0].set_xlabel("Mileage (km)")
    axes[1, 0].set_ylabel("Asking price (EUR)")

    ordered = metrics.sort_values("mae_eur", ascending=False)
    axes[1, 1].barh(ordered["model"], ordered["mae_eur"], color="#7c3aed")
    axes[1, 1].set_title("Holdout MAE by model", loc="left", weight="bold")
    axes[1, 1].set_xlabel("Mean absolute error (EUR; lower is better)")

    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("German Used-Car Market — Portfolio Analysis", fontsize=17, weight="bold", x=0.05, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(image_dir / "market_analysis.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.8))
    fuels = tables["fuel_analysis"].query("listings >= 100").sort_values("median_price_eur")
    ax.barh(fuels["fuel_type"], fuels["median_price_eur"], color="#0f766e")
    ax.set_title("Median asking price by fuel type", loc="left", weight="bold")
    ax.set_xlabel("EUR (descriptive, unadjusted)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(image_dir / "fuel_price_comparison.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
