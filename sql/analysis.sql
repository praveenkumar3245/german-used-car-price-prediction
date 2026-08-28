-- German Used-Car Market Analysis
-- Run against data/processed/used_cars.sqlite after scripts/run_pipeline.py.

-- 1) Executive market overview
SELECT
    COUNT(*) AS listings,
    ROUND(AVG(price_eur), 0) AS average_price_eur,
    ROUND(AVG(mileage_km), 0) AS average_mileage_km,
    ROUND(AVG(vehicle_age), 1) AS average_vehicle_age,
    COUNT(DISTINCT brand) AS brands,
    COUNT(DISTINCT brand || ' ' || model) AS brand_models
FROM vehicle_listings;

-- 2) Which high-volume brands have the strongest descriptive retention index?
SELECT
    brand,
    ROUND(median_price_age_0_3, 0) AS median_price_age_0_3,
    ROUND(median_price_age_7_10, 0) AS median_price_age_7_10,
    ROUND(retention_index * 100, 1) AS retention_index_pct,
    listing_count
FROM brand_value_retention
WHERE listing_count >= 120
ORDER BY retention_index DESC
LIMIT 15;

-- 3) How asking prices differ across mileage bands
SELECT *
FROM mileage_analysis
ORDER BY CASE mileage_band
    WHEN '0–25k' THEN 1
    WHEN '25–75k' THEN 2
    WHEN '75–125k' THEN 3
    WHEN '125–200k' THEN 4
    ELSE 5 END;

-- 4) Petrol vs diesel and alternative fuels (descriptive, not causal)
SELECT
    fuel_type,
    listings,
    ROUND(median_price_eur, 0) AS median_price_eur,
    ROUND(median_age_years, 1) AS median_age_years,
    ROUND(median_horsepower, 0) AS median_horsepower
FROM fuel_analysis
WHERE listings >= 100
ORDER BY median_price_eur DESC;

-- 5) Automatic vs manual market premium, alongside mix indicators
SELECT
    transmission,
    listings,
    ROUND(median_price_eur, 0) AS median_price_eur,
    ROUND(median_age_years, 1) AS median_age_years,
    ROUND(median_horsepower, 0) AS median_horsepower
FROM transmission_analysis
ORDER BY median_price_eur DESC;

-- 6) Median depreciation curve by age
SELECT vehicle_age, listings, ROUND(median_price_eur, 0) AS median_price_eur
FROM age_depreciation
WHERE listings >= 100
ORDER BY vehicle_age;

-- 7) Model comparison on the untouched 20% holdout set
SELECT
    model,
    ROUND(mae_eur, 0) AS mae_eur,
    ROUND(rmse_eur, 0) AS rmse_eur,
    ROUND(r2, 3) AS r2
FROM model_results
ORDER BY rmse_eur;

