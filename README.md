# German Used Car Price Prediction & Market Analysis

An end-to-end portfolio project that analyzes the German used-car market, compares four regression models, explains the winning model and deploys it as an interactive price estimator.

![Streamlit price estimator](images/dashboard.png)

## Executive summary

The project uses a reproducible 60,000-row sample of real German AutoScout24 listings from a June 2023 market snapshot. After data-quality rules and duplicate removal, 57,625 listings remain. All model metrics come from the same untouched 20% holdout set.

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| **XGBoost** | **€3,391** | **€6,715** | **0.874** |
| Random Forest | €3,453 | €6,944 | 0.866 |
| Linear Regression | €4,531 | €8,228 | 0.811 |
| Dummy Regressor | €12,061 | €19,363 | -0.045 |

XGBoost reduced MAE by 71.9% versus the median-price dummy baseline. Random Forest performed nearly as well, while XGBoost reduced RMSE by a further 3.3%, indicating fewer costly large errors. Linear Regression was materially weaker because price depreciation, mileage effects and brand/model interactions are not purely additive or linear.

> The model estimates **historical June 2023 asking prices**, not today's prices or completed transaction values.

## Business findings and recommendations

- **Model and brand dominate predictive contribution.** They account for 59.2% and 22.0% of aggregated XGBoost importance. Listing forms should validate these fields and monitoring should flag unseen or drifting model names.

- **Mileage is commercially meaningful.** Listings with 125–200k km have a 62.7% lower median asking price than listings below 25k km. Appraisal workflows should show both total mileage and `km_per_year` to expose unusually intensive use.

- **Automatic listings show a 92.8% higher raw median price than manual listings.** This is not a universal automatic premium: automatic vehicles in the sample are also newer and more powerful. Use the model or within-model comparables instead of applying a flat markup.

- **Diesel's raw median is 10.6% above petrol.** Fuel comparisons should be segmented by model, age, power and mileage before changing inventory or pricing strategy.

- **Jaguar leads the descriptive brand-retention index at 86%.** This compares median 7–10-year listings with 0–3-year listings. It is a useful screening signal, but model mix can distort it, so purchasing decisions should be validated at model/equipment level.

These are portfolio recommendations, not causal claims. Each generated insight includes an interpretation caveat in `data/processed/business_insights.json` and in the Streamlit app.

## What is included

```text
german-used-car-price-prediction/
├── README.md
├── requirements.txt
├── data/
│   ├── raw/
│   │   ├── README.md
│   │   └── germany_used_cars_sample.csv
│   └── processed/
│       ├── used_cars_clean.csv
│       ├── used_cars.sqlite
│       ├── model_metrics.csv
│       ├── feature_importance.csv
│       └── business_insights.json
├── notebooks/
│   ├── 01_eda.ipynb
│   └── 02_modeling.ipynb
├── sql/
│   └── analysis.sql
├── src/
│   ├── preprocessing.py
│   ├── train.py
│   └── analysis.py
├── scripts/
│   └── run_pipeline.py
├── models/
│   ├── price_model.pkl
│   └── model_metadata.json
├── app/
│   └── app.py
├── images/
│   ├── dashboard.png
│   ├── market_analysis.png
│   ├── feature_importance.png
│   └── shap_summary.png
└── tests/
    └── test_project.py
```

## Leakage-safe modeling design

```text
Raw listings
    ↓
Deterministic cleaning + feature engineering
    ↓
80/20 train/test split
    ↓
Pipeline fitted on training rows only
  ├── median numeric imputation
  ├── standardization
  └── one-hot category vocabulary
    ↓
Dummy → Linear → Random Forest → XGBoost
    ↓
One final evaluation on untouched test rows
```

The split occurs before any learned transformation. Each estimator has its own scikit-learn `Pipeline`, so imputation values, scaling parameters and categories cannot learn from holdout data.

Engineered features:

```python
vehicle_age = 2023 - year
km_per_year = mileage_km / max(vehicle_age, 1)
```

The 2023 snapshot year is deliberate. Using the current calendar year would incorrectly age historical listings every time the pipeline runs.

## Run locally on Windows

Because the repository name is long, a short virtual-environment path avoids Windows path-length problems with Streamlit:

```powershell
cd "C:\path\to\german-used-car-price-prediction"

$CarVenv = "$env:LOCALAPPDATA\venvs\cars"
py -3.12 -m venv $CarVenv
& "$CarVenv\Scripts\python.exe" -m pip install --upgrade pip
& "$CarVenv\Scripts\python.exe" -m pip install -r .\requirements.txt
```

The trained artifacts are already included, so the app can start immediately:

```powershell
& "$CarVenv\Scripts\python.exe" -m streamlit run .\app\app.py
```

Open [http://localhost:8501](http://localhost:8501). Stop the server with `Ctrl+C`.

To reproduce cleaning, training, model comparison, SHAP, charts and the SQLite warehouse:

```powershell
& "$CarVenv\Scripts\python.exe" .\scripts\run_pipeline.py
```

Run the quality suite:

```powershell
& "$CarVenv\Scripts\python.exe" -m unittest discover -s tests -v
```

macOS/Linux users can use a normal `.venv` and the equivalent `python` commands.

## Streamlit application

The app lets a user choose brand, model, registration year, mileage, fuel, transmission and horsepower. It returns:

- the estimated asking price and observed holdout MAE;
- local XGBoost contribution values showing which factors moved the estimate;
- five nearest comparable listings;
- model-comparison metrics;
- business recommendations with interpretation caveats.

The example BMW 320 configuration in the screenshot is estimated at **€29,113**, with nearby listings visible directly below it.

## Explainability

![SHAP summary](images/shap_summary.png)

The project reports two complementary explanations:

- **Aggregated XGBoost importance** answers which fields the model relies on most globally.
- **SHAP values** show both contribution size and direction across a holdout sample. The app also computes local XGBoost contribution values for each prediction.

Importance is predictive, not causal. A feature can be useful to the model without being a business lever.

## SQL analysis

`sql/analysis.sql` runs against `data/processed/used_cars.sqlite` and includes queries for:

- executive market KPIs;
- brand value-retention index;
- mileage bands;
- petrol, diesel and alternative fuels;
- automatic versus manual market mix;
- depreciation by vehicle age;
- holdout model comparison.

![Market-analysis overview](images/market_analysis.png)

## Data source and cleaning

The source is the [CC0 Germany Used Cars Dataset 2023](https://www.kaggle.com/datasets/wspirat/germany-used-cars-dataset-2023), containing 251,079 AutoScout24 Germany listings collected on 24 June 2023. This repository includes a deterministic 60,000-row sample to keep cloning and retraining practical; instructions for using the complete file are in `data/raw/README.md`.

Cleaning rules:

- coerce year, price, horsepower and mileage to numeric values;
- standardize brand, fuel and transmission labels;
- exclude incomplete rows required for modeling;
- keep years 1995–2023, prices €1,500–€180,000, power 45–600 HP and mileage 0–400,000 km;
- remove exact duplicates across model features and target;
- preserve an audit trail in `data/processed/pipeline_report.json`.

| Cleaning stage | Rows |
|---|---:|
| Raw reproducible sample | 60,000 |
| After required-value checks | 59,905 |
| After plausibility filters | 58,660 |
| After duplicate removal | 57,625 |

## Interview discussion points

1. **Why MAE first?** It translates directly into the typical euro error and is less dominated by a few expensive vehicles than RMSE.
2. **Why keep RMSE?** Large pricing misses matter commercially, so RMSE makes that tail risk visible.
3. **Why did trees win?** Depreciation is nonlinear and price depends on interactions among model, age, mileage, power and transmission.
4. **Why can R² be high while MAE is still €3.4k?** The market spans a wide price range; explained variance does not make every individual estimate precise.
5. **What would improve production readiness?** Current transaction prices, equipment/trim, condition, accident history, location, seller type, time-based validation and prediction intervals.

## Limitations

- The target is listing price, not final sale price.
- The snapshot is historical and should not be presented as a current valuation tool.
- Brand-retention and transmission/fuel comparisons are descriptive and affected by vehicle mix.
- The random split measures within-snapshot generalization; a production model should add time-based validation.
- Condition, trim, service history, accidents and location are absent.

## License

Code is released under the MIT License. The bundled source-data sample is derived from a CC0 dataset; see `data/raw/README.md` for provenance.

