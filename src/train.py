"""Leakage-safe model training, comparison and explainability artifacts."""

from __future__ import annotations

import json
import os
from pathlib import Path

import joblib

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / ".matplotlib"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from src.preprocessing import (
    CATEGORICAL_FEATURES,
    MODEL_FEATURES,
    NUMERIC_FEATURES,
    SNAPSHOT_YEAR,
    TARGET,
    build_preprocessor,
)

RANDOM_STATE = 42


def _models() -> dict[str, object]:
    return {
        "Dummy Regressor": DummyRegressor(strategy="median"),
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=220,
            min_samples_leaf=2,
            max_features=0.8,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        "XGBoost": XGBRegressor(
            n_estimators=450,
            max_depth=7,
            learning_rate=0.05,
            min_child_weight=4,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=2.0,
            objective="reg:squarederror",
            eval_metric="rmse",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
    }


def _feature_group(transformed_name: str) -> str:
    name = transformed_name.split("__", 1)[-1]
    if name in NUMERIC_FEATURES:
        return name
    for column in CATEGORICAL_FEATURES:
        if name.startswith(f"{column}_"):
            return column
    return name


def _save_feature_importance(
    pipeline: Pipeline, output_path: Path, image_path: Path
) -> pd.DataFrame:
    preprocessor = pipeline.named_steps["preprocessor"]
    estimator = pipeline.named_steps["model"]
    names = preprocessor.get_feature_names_out()
    values = getattr(estimator, "feature_importances_", None)
    if values is None:
        return pd.DataFrame(columns=["feature", "importance"])

    detailed = pd.DataFrame(
        {"transformed_feature": names, "importance": np.asarray(values, dtype=float)}
    )
    detailed["feature"] = detailed["transformed_feature"].map(_feature_group)
    grouped = (
        detailed.groupby("feature", as_index=False)["importance"]
        .sum()
        .sort_values("importance", ascending=False)
    )
    grouped["importance"] = grouped["importance"] / grouped["importance"].sum()
    grouped.to_csv(output_path, index=False)

    chart = grouped.sort_values("importance").tail(10)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.barh(chart["feature"], chart["importance"], color="#1f9d8a")
    ax.set_title("XGBoost feature importance (gain share)", loc="left", weight="bold")
    ax.set_xlabel("Importance share")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(image_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return grouped


def _save_shap_summary(pipeline: Pipeline, x_test: pd.DataFrame, path: Path) -> bool:
    try:
        import shap

        transformed = pipeline.named_steps["preprocessor"].transform(
            x_test.sample(min(350, len(x_test)), random_state=RANDOM_STATE)
        )
        if hasattr(transformed, "toarray"):
            transformed = transformed.toarray()
        explainer = shap.TreeExplainer(pipeline.named_steps["model"])
        shap_values = explainer.shap_values(transformed)
        names = pipeline.named_steps["preprocessor"].get_feature_names_out()
        plt.figure(figsize=(9, 6))
        shap.summary_plot(
            shap_values,
            transformed,
            feature_names=names,
            max_display=15,
            show=False,
        )
        plt.tight_layout()
        plt.savefig(path, dpi=180, bbox_inches="tight")
        plt.close()
        return True
    except Exception as exc:  # SHAP is optional at inference time.
        path.with_suffix(".txt").write_text(
            f"SHAP generation was skipped: {type(exc).__name__}: {exc}\n",
            encoding="utf-8",
        )
        return False


def train_and_compare(
    data: pd.DataFrame,
    *,
    model_dir: str | Path,
    processed_dir: str | Path,
    image_dir: str | Path,
) -> dict[str, object]:
    """Split first, then fit preprocessing and each model on training rows only."""
    model_dir = Path(model_dir)
    processed_dir = Path(processed_dir)
    image_dir = Path(image_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)
    image_dir.mkdir(parents=True, exist_ok=True)

    x = data[MODEL_FEATURES].copy()
    y = data[TARGET].copy()
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=RANDOM_STATE
    )

    base_preprocessor = build_preprocessor()
    fitted: dict[str, Pipeline] = {}
    rows: list[dict[str, float | str]] = []
    predictions = pd.DataFrame({"actual_price_eur": y_test.reset_index(drop=True)})

    for name, estimator in _models().items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", clone(base_preprocessor)),
                ("model", estimator),
            ]
        )
        pipeline.fit(x_train, y_train)
        predicted = pipeline.predict(x_test)
        fitted[name] = pipeline
        rows.append(
            {
                "model": name,
                "mae_eur": mean_absolute_error(y_test, predicted),
                "rmse_eur": mean_squared_error(y_test, predicted) ** 0.5,
                "r2": r2_score(y_test, predicted),
            }
        )
        predictions[name.lower().replace(" ", "_") + "_prediction"] = predicted

    metrics = pd.DataFrame(rows).sort_values("rmse_eur").reset_index(drop=True)
    metrics.to_csv(processed_dir / "model_metrics.csv", index=False)
    predictions.to_csv(processed_dir / "test_predictions.csv", index=False)

    best_name = str(metrics.iloc[0]["model"])
    best_pipeline = fitted[best_name]
    bundle = {
        "pipeline": best_pipeline,
        "model_name": best_name,
        "features": MODEL_FEATURES,
        "snapshot_year": SNAPSHOT_YEAR,
        "training_rows": len(x_train),
        "test_rows": len(x_test),
    }
    joblib.dump(bundle, model_dir / "price_model.pkl", compress=3)

    importance = _save_feature_importance(
        fitted["XGBoost"],
        processed_dir / "feature_importance.csv",
        image_dir / "feature_importance.png",
    )
    shap_created = _save_shap_summary(
        fitted["XGBoost"], x_test, image_dir / "shap_summary.png"
    )

    metadata = {
        "best_model": best_name,
        "snapshot_year": SNAPSHOT_YEAR,
        "training_rows": len(x_train),
        "test_rows": len(x_test),
        "random_state": RANDOM_STATE,
        "features": MODEL_FEATURES,
        "target": TARGET,
        "split_before_learned_preprocessing": True,
        "shap_summary_created": shap_created,
        "metrics": metrics.round(4).to_dict(orient="records"),
        "top_features": importance.head(5).round(4).to_dict(orient="records"),
    }
    (model_dir / "model_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    return metadata
