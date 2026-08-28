# Raw data

The repository includes `germany_used_cars_sample.csv`, a deterministic 60,000-row sample of the CC0-licensed **Germany Used Cars Dataset 2023**. The source contains 251,079 German AutoScout24 listings and reflects a market snapshot collected on 24 June 2023.

Source: https://www.kaggle.com/datasets/wspirat/germany-used-cars-dataset-2023

To train on the complete dataset:

1. Download `car-price-raw-data.csv` from the source page.
2. Save it as `data/raw/car-price-raw-data-full.csv` (this path is ignored by Git).
3. Run:

```powershell
python scripts/run_pipeline.py --raw data/raw/car-price-raw-data-full.csv
```

The code and generated analysis are portfolio work; the source data remains under CC0.

