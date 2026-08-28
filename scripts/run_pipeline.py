"""Run cleaning, model training, explainability, SQL export and charts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd  # noqa: E402

from src.analysis import save_market_outputs  # noqa: E402
from src.preprocessing import load_and_clean_data  # noqa: E402
from src.train import train_and_compare  # noqa: E402


def run(raw_path: Path) -> dict[str, object]:
    processed_dir = PROJECT_ROOT / "data" / "processed"
    model_dir = PROJECT_ROOT / "models"
    image_dir = PROJECT_ROOT / "images"
    processed_dir.mkdir(parents=True, exist_ok=True)

    cleaned, audit = load_and_clean_data(raw_path)
    cleaned.to_csv(processed_dir / "used_cars_clean.csv", index=False)

    metadata = train_and_compare(
        cleaned,
        model_dir=model_dir,
        processed_dir=processed_dir,
        image_dir=image_dir,
    )
    metrics = pd.read_csv(processed_dir / "model_metrics.csv")
    importance = pd.read_csv(processed_dir / "feature_importance.csv")
    insights = save_market_outputs(
        cleaned,
        metrics,
        importance,
        processed_dir=processed_dir,
        image_dir=image_dir,
    )

    report = {
        "dataset": str(raw_path.relative_to(PROJECT_ROOT)),
        "cleaning_audit": audit,
        "best_model": metadata["best_model"],
        "model_metrics": metadata["metrics"],
        "business_insights": insights,
        "artifacts": {
            "model": "models/price_model.pkl",
            "database": "data/processed/used_cars.sqlite",
            "clean_data": "data/processed/used_cars_clean.csv",
        },
    }
    (processed_dir / "pipeline_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw",
        type=Path,
        default=PROJECT_ROOT / "data" / "raw" / "germany_used_cars_sample.csv",
        help="Raw CC0 AutoScout24 CSV. Defaults to the bundled reproducible sample.",
    )
    args = parser.parse_args()
    if not args.raw.exists():
        raise SystemExit(
            f"Raw data not found at {args.raw}. See data/raw/README.md for download instructions."
        )
    print(json.dumps(run(args.raw.resolve()), indent=2, ensure_ascii=False))

