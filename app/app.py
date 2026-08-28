"""Interactive German used-car price estimator and market intelligence app."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import joblib

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / ".matplotlib"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from xgboost import DMatrix

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing import MODEL_FEATURES, SNAPSHOT_YEAR, make_prediction_row  # noqa: E402

st.set_page_config(
    page_title="German Used-Car Price Estimator",
    page_icon="🚗",
    layout="wide",
)

st.markdown(
    """
    <style>
    .stApp {background: #f6f8fb; color: #172033;}
    .block-container {max-width: 1220px; padding-top: 2rem;}
    .hero {padding: 1.65rem 1.8rem; border-radius: 20px;
           background: linear-gradient(115deg, #102a43 0%, #0f766e 100%);
           color: white; margin-bottom: 1.1rem; box-shadow: 0 12px 28px rgba(15,42,67,.18);}
    .hero h1 {font-size: 2.05rem; margin: 0 0 .35rem 0; color: white;}
    .hero p {font-size: 1rem; margin: 0; color: #d8f3ef;}
    .result-card {padding: 1.35rem 1.5rem; border-radius: 18px; background: white;
                  border: 1px solid #dbe5ed; box-shadow: 0 8px 24px rgba(15,42,67,.07);}
    .result-label {color: #637083; font-size: .92rem; font-weight: 650; text-transform: uppercase;}
    .result-value {color: #0f766e; font-size: 2.55rem; font-weight: 800; line-height: 1.2;}
    .result-note {color: #637083; font-size: .9rem; margin-top: .4rem;}
    div[data-testid="stMetric"] {background: white; border: 1px solid #e1e8ef;
                                 padding: .8rem 1rem; border-radius: 14px;}
    div[data-testid="stMetric"] [data-testid="stMetricLabel"],
    div[data-testid="stMetric"] [data-testid="stMetricLabel"] p {
        color: #5b677a !important;
    }
    div[data-testid="stMetric"] [data-testid="stMetricValue"],
    div[data-testid="stMetric"] [data-testid="stMetricValue"] div {
        color: #102a43 !important;
    }
    button[data-baseweb="tab"],
    button[data-baseweb="tab"] p {
        color: #526274 !important;
        font-weight: 600 !important;
    }
    button[data-baseweb="tab"][aria-selected="true"],
    button[data-baseweb="tab"][aria-selected="true"] p {
        color: #d9363e !important;
    }
    </style>
    <div class="hero">
      <h1>🚗 German Used-Car Price Estimator</h1>
      <p>Evidence-based asking-price estimates from German AutoScout24 listings, with comparable vehicles and explainable model factors.</p>
    </div>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model_bundle() -> dict[str, object]:
    return joblib.load(PROJECT_ROOT / "models" / "price_model.pkl")


@st.cache_data
def load_artifacts() -> tuple[pd.DataFrame, pd.DataFrame, dict, list[dict]]:
    processed = PROJECT_ROOT / "data" / "processed"
    cars = pd.read_csv(processed / "used_cars_clean.csv")
    metrics = pd.read_csv(processed / "model_metrics.csv")
    metadata = json.loads((PROJECT_ROOT / "models" / "model_metadata.json").read_text(encoding="utf-8"))
    insights = json.loads((processed / "business_insights.json").read_text(encoding="utf-8"))
    return cars, metrics, metadata, insights


def euro(value: float) -> str:
    return f"€{value:,.0f}".replace(",", ".")


def find_comparables(cars: pd.DataFrame, row: pd.DataFrame, limit: int = 5) -> pd.DataFrame:
    item = row.iloc[0]
    candidates = cars[(cars["brand"] == item["brand"]) & (cars["model"] == item["model"])].copy()
    if len(candidates) < limit:
        candidates = cars[cars["brand"] == item["brand"]].copy()
    if candidates.empty:
        candidates = cars.copy()

    candidates["distance"] = (
        (candidates["vehicle_age"] - item["vehicle_age"]).abs() / 4
        + (candidates["mileage_km"] - item["mileage_km"]).abs() / 50_000
        + (candidates["horsepower"] - item["horsepower"]).abs() / 80
        + (candidates["fuel_type"] != item["fuel_type"]).astype(float) * 0.5
        + (candidates["transmission"] != item["transmission"]).astype(float) * 0.5
    )
    result = candidates.nsmallest(limit, "distance").copy()
    result["Vehicle"] = result["brand"] + " " + result["model"]
    result["Price"] = result["price_eur"].map(euro)
    result["Mileage"] = result["mileage_km"].map(lambda x: f"{x:,.0f} km".replace(",", "."))
    result["Power"] = result["horsepower"].map(lambda x: f"{x:.0f} HP")
    return result[["Vehicle", "year", "Mileage", "fuel_type", "transmission", "Power", "Price"]].rename(
        columns={"year": "Year", "fuel_type": "Fuel", "transmission": "Transmission"}
    )


def local_contributions(bundle: dict[str, object], row: pd.DataFrame) -> pd.DataFrame:
    pipeline = bundle["pipeline"]
    preprocessor = pipeline.named_steps["preprocessor"]
    estimator = pipeline.named_steps["model"]
    transformed = preprocessor.transform(row[MODEL_FEATURES])
    values = estimator.get_booster().predict(DMatrix(transformed), pred_contribs=True)[0][:-1]
    names = preprocessor.get_feature_names_out()
    grouped: dict[str, float] = {}
    for name, value in zip(names, values, strict=False):
        clean = name.split("__", 1)[-1]
        feature = next(
            (column for column in ["brand", "model", "fuel_type", "transmission"] if clean.startswith(f"{column}_")),
            clean,
        )
        grouped[feature] = grouped.get(feature, 0.0) + float(value)
    result = pd.DataFrame({"Factor": grouped.keys(), "Impact": grouped.values()})
    result["Factor"] = result["Factor"].str.replace("_", " ").str.title()
    return result.reindex(result["Impact"].abs().sort_values(ascending=False).index).head(7)


try:
    bundle = load_model_bundle()
    cars, metrics, metadata, insights = load_artifacts()
except FileNotFoundError:
    st.error("Project artifacts are missing. Run `python scripts/run_pipeline.py` from the repository root first.")
    st.stop()

with st.sidebar:
    st.header("Vehicle details")
    brands = sorted(cars["brand"].unique())
    default_brand = brands.index("BMW") if "BMW" in brands else 0
    brand = st.selectbox("Brand", brands, index=default_brand)
    models = sorted(cars.loc[cars["brand"] == brand, "model"].unique())
    default_model = models.index("320") if "320" in models else 0
    model = st.selectbox("Model", models, index=default_model)
    year = st.slider("Year", int(cars["year"].min()), SNAPSHOT_YEAR, 2019)
    mileage = st.number_input("Mileage (km)", min_value=0, max_value=400_000, value=75_000, step=5_000)
    fuels = sorted(cars["fuel_type"].unique())
    default_fuel = fuels.index("Diesel") if "Diesel" in fuels else 0
    fuel = st.selectbox("Fuel", fuels, index=default_fuel)
    transmission = st.selectbox("Transmission", sorted(cars["transmission"].unique()))
    horsepower = st.slider("Power (HP)", 45, 600, 190, 5)
    predict = st.button("Predict price", type="primary", width="stretch")

row = make_prediction_row(
    brand=brand,
    model=model,
    year=year,
    mileage_km=mileage,
    fuel_type=fuel,
    transmission=transmission,
    horsepower=horsepower,
)
prediction = max(0.0, float(bundle["pipeline"].predict(row)[0]))
best_metrics = metrics.loc[metrics["model"] == bundle["model_name"]].iloc[0]

left, right = st.columns([1.08, 1], gap="large")
with left:
    st.subheader("Estimated market price")
    st.markdown(
        f"""
        <div class="result-card">
          <div class="result-label">Model estimate</div>
          <div class="result-value">{euro(prediction)}</div>
          <div class="result-note">Typical holdout error: ±{euro(float(best_metrics['mae_eur']))} MAE. This is an asking-price estimate, not a valuation guarantee.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption(f"Prediction uses {bundle['model_name']} · June {SNAPSHOT_YEAR} market snapshot")

with right:
    st.subheader("What moved this estimate?")
    if bundle["model_name"] == "XGBoost":
        factors = local_contributions(bundle, row).sort_values("Impact")
        colors = ["#dc6b5f" if value < 0 else "#1f9d8a" for value in factors["Impact"]]
        fig, ax = plt.subplots(figsize=(6.4, 3.2))
        ax.barh(factors["Factor"], factors["Impact"], color=colors)
        ax.axvline(0, color="#8391a2", linewidth=0.8)
        ax.set_xlabel("Contribution to prediction (EUR)")
        ax.spines[["top", "right", "left"]].set_visible(False)
        fig.tight_layout()
        st.pyplot(fig, width="stretch")
        plt.close(fig)
    else:
        st.info("Local factor contributions are available when XGBoost is the selected model.")

st.divider()
st.subheader("Comparable vehicles in the dataset")
comparables = find_comparables(cars, row)
st.dataframe(comparables, hide_index=True, width="stretch")
st.caption("Nearest listings are selected by brand/model, age, mileage, power, fuel and transmission. Prices are historical June 2023 asking prices.")

st.divider()
st.subheader("Model and market evidence")
metric_cols = st.columns(4)
metric_cols[0].metric("Best model", metadata["best_model"])
metric_cols[1].metric("Holdout MAE", euro(float(best_metrics["mae_eur"])))
metric_cols[2].metric("Holdout RMSE", euro(float(best_metrics["rmse_eur"])))
metric_cols[3].metric("Holdout R²", f"{float(best_metrics['r2']):.3f}")

tab1, tab2, tab3 = st.tabs(["Business recommendations", "Model comparison", "Methodology"])
with tab1:
    for item in insights:
        st.markdown(f"**Finding:** {item['finding']}")
        st.write(item["recommendation"])
        st.caption(f"Interpretation note: {item['caveat']}")
with tab2:
    display_metrics = metrics.copy()
    display_metrics["mae_eur"] = display_metrics["mae_eur"].map(euro)
    display_metrics["rmse_eur"] = display_metrics["rmse_eur"].map(euro)
    display_metrics["r2"] = display_metrics["r2"].map(lambda value: f"{value:.3f}")
    st.dataframe(
        display_metrics.rename(columns={"model": "Model", "mae_eur": "MAE", "rmse_eur": "RMSE", "r2": "R²"}),
        hide_index=True,
        width="stretch",
    )
with tab3:
    st.write(
        "The data is split 80/20 before learned preprocessing. Median imputation, scaling and "
        "one-hot category vocabularies are fitted only on training rows inside each model pipeline. "
        "All reported metrics come from the untouched holdout set."
    )
    st.write(
        "Vehicle age is measured at the dataset snapshot (2023), not today's year, so a 2019 car "
        "is represented as four years old exactly as it was when listed."
    )

if predict:
    st.toast("Price estimate updated", icon="✅")
