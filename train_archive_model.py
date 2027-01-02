"""Train a Random Forest car price model on the multi-CSV dataset in Downloads/archive.

Saves NEW artifacts so the existing car_price_model.pkl and model_metrics.json
(and all CSV files in archive/) remain completely untouched:
  - car_price_rf_model.joblib
  - car_price_rf_metadata.json
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET_DIR = Path(
    os.environ.get("DATASET_DIR", r"C:\Users\arjun\Downloads\archive")
)
MODEL_PATH = BASE_DIR / "car_price_rf_model.joblib"
METADATA_PATH = BASE_DIR / "car_price_rf_metadata.json"

USD_TO_INR = float(os.environ.get("USD_TO_INR", "84.0"))

CATEGORICAL_FEATURES = ["Manufacturer", "Model", "Fuel", "Transmission"]
NUMERIC_FEATURES = ["Year", "Mileage", "EngineVolume", "Airbags"]
FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES


def load_and_clean_dataset(dataset_dir: Path = DEFAULT_DATASET_DIR) -> pd.DataFrame:
    """Merge and clean the relational CSV dataset from dataset_dir."""
    required_files = [
        "applications.csv",
        "primary_features.csv",
        "depreciation.csv",
        "price.csv",
        "mans.csv",
        "models.csv",
        "fuel.csv",
        "gear.csv",
    ]
    missing = [name for name in required_files if not (dataset_dir / name).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing required dataset files in {dataset_dir}: {', '.join(missing)}"
        )

    apps = pd.read_csv(
        dataset_dir / "applications.csv", usecols=["app_id", "vehicle_type"]
    )
    pf = pd.read_csv(
        dataset_dir / "primary_features.csv",
        usecols=["app_id", "fuel_type_id", "gear_type_id", "man_id", "model_id"],
    )
    dep = pd.read_csv(
        dataset_dir / "depreciation.csv",
        usecols=["app_id", "car_run_km", "engine_volume", "prod_year", "airbags"],
    )
    pr = pd.read_csv(dataset_dir / "price.csv", usecols=["app_id", "price"])
    mans = pd.read_csv(dataset_dir / "mans.csv", usecols=["id", "man_name"])
    models = pd.read_csv(dataset_dir / "models.csv", usecols=["id", "model_name"])
    fuel = pd.read_csv(dataset_dir / "fuel.csv", usecols=["id", "fuel_type"])
    gear = pd.read_csv(dataset_dir / "gear.csv", usecols=["id", "gear_type"])

    df = (
        pf.merge(apps, on="app_id", how="inner")
        .merge(dep, on="app_id", how="inner")
        .merge(pr, on="app_id", how="inner")
        .merge(mans, left_on="man_id", right_on="id", how="left")
        .merge(
            models,
            left_on="model_id",
            right_on="id",
            how="left",
            suffixes=("_man", "_mod"),
        )
        .merge(fuel, left_on="fuel_type_id", right_on="id", how="left")
        .merge(gear, left_on="gear_type_id", right_on="id", how="left")
    )

    df = df[df["vehicle_type"].astype(str).str.lower() == "car"].copy()
    df["Manufacturer"] = df["man_name"].fillna("").astype(str).str.strip()
    df["Model"] = df["model_name"].fillna("").astype(str).str.strip()
    df["Fuel"] = df["fuel_type"].fillna("").astype(str).str.strip()
    df["Transmission"] = df["gear_type"].fillna("").astype(str).str.strip()
    df["Year"] = pd.to_numeric(df["prod_year"], errors="coerce")
    df["Mileage"] = pd.to_numeric(df["car_run_km"], errors="coerce")
    df["EngineVolume"] = pd.to_numeric(df["engine_volume"], errors="coerce")
    df["Airbags"] = pd.to_numeric(df["airbags"], errors="coerce")
    df["PriceUSD"] = pd.to_numeric(df["price"], errors="coerce")

    df = df.dropna(subset=FEATURES + ["PriceUSD"]).copy()

    # Keep only realistic passenger car records
    df = df[
        (df["Manufacturer"] != "")
        & (df["Model"] != "")
        & (df["Fuel"] != "")
        & (df["Fuel"] != "Unknown")
        & (df["Transmission"] != "")
        & (df["Transmission"] != "Unknown")
        & (df["PriceUSD"] >= 500)
        & (df["PriceUSD"] <= 250000)
        & (df["Year"] >= 1990)
        & (df["Year"] <= 2025)
        & (df["Mileage"] >= 0)
        & (df["Mileage"] <= 1000000)
        & (df["Airbags"] >= 0)
        & (df["Airbags"] <= 12)
        & (df["EngineVolume"] >= 0)
        & (df["EngineVolume"] <= 8000)
    ].copy()

    # Electric listings often use placeholder engine volume values (0, 50, 100 cc).
    is_electric = df["Fuel"] == "Electric"
    df.loc[is_electric & (df["EngineVolume"] < 600), "EngineVolume"] = 0
    df = df[is_electric | (df["EngineVolume"] >= 600)].copy()

    # Drop ultra-rare fuel types with fewer than 20 rows (e.g., Hydrogen, Gas/Petrol).
    fuel_counts = df["Fuel"].value_counts()
    valid_fuels = fuel_counts[fuel_counts >= 20].index
    df = df[df["Fuel"].isin(valid_fuels)].copy()

    df["Year"] = df["Year"].astype(int)
    df["Mileage"] = df["Mileage"].astype(int)
    df["EngineVolume"] = df["EngineVolume"].astype(int)
    df["Airbags"] = df["Airbags"].astype(int)
    df["PriceINR"] = df["PriceUSD"] * USD_TO_INR

    # Deduplicate exact listing repeats so evaluation is honest.
    df = df.drop_duplicates(subset=FEATURES + ["PriceUSD"]).reset_index(drop=True)
    return df


def build_metadata(
    df: pd.DataFrame,
    mae_inr: float,
    mae_usd: float,
    rmse_inr: float,
    r2_score_val: float,
    r2_log_val: float,
    train_rows: int,
    test_rows: int,
) -> dict:
    """Build dropdown mappings, per-model defaults, and model metrics metadata."""
    manufacturer_models: dict[str, list[str]] = {}
    model_defaults: dict[str, dict[str, dict]] = {}

    for man, man_df in df.groupby("Manufacturer"):
        sorted_models = sorted(man_df["Model"].unique().tolist())
        manufacturer_models[man] = sorted_models
        man_defaults: dict[str, dict] = {}
        for mod, mod_df in man_df.groupby("Model"):
            man_defaults[mod] = {
                "fuel": str(mod_df["Fuel"].mode().iloc[0]),
                "transmission": str(mod_df["Transmission"].mode().iloc[0]),
                "engine_volume": int(round(float(mod_df["EngineVolume"].median()) / 100) * 100),
                "airbags": int(round(float(mod_df["Airbags"].median()))),
                "year": int(round(float(mod_df["Year"].median()))),
                "mileage": int(round(float(mod_df["Mileage"].median()) / 1000) * 1000),
                "count": int(len(mod_df)),
            }
        model_defaults[man] = man_defaults

    # Keep manufacturers sorted by name, while also storing popular ones for convenience.
    popular_manufacturers = (
        df["Manufacturer"].value_counts().head(12).index.tolist()
    )

    return {
        "model_file": MODEL_PATH.name,
        "dataset_dir": str(DEFAULT_DATASET_DIR),
        "dataset_rows": int(len(df)),
        "train_rows": int(train_rows),
        "test_rows": int(test_rows),
        "currency": "INR",
        "source_currency": "USD",
        "usd_to_inr": USD_TO_INR,
        "metrics": {
            "mae_inr": round(mae_inr, 2),
            "mae_usd": round(mae_usd, 2),
            "rmse_inr": round(rmse_inr, 2),
            "r2": round(r2_score_val, 4),
            "r2_log": round(r2_log_val, 4),
        },
        "features": FEATURES,
        "manufacturers": sorted(manufacturer_models.keys()),
        "popular_manufacturers": popular_manufacturers,
        "manufacturer_models": manufacturer_models,
        "model_defaults": model_defaults,
        "fuels": sorted(df["Fuel"].unique().tolist()),
        "transmissions": sorted(df["Transmission"].unique().tolist()),
        "ranges": {
            "year_min": int(df["Year"].min()),
            "year_max": int(df["Year"].max()),
            "mileage_min": 0,
            "mileage_max": 1000000,
            "engine_volume_min": 0,
            "engine_volume_max": 8000,
            "airbags_min": 0,
            "airbags_max": 12,
        },
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }


def train_and_save(dataset_dir: Path = DEFAULT_DATASET_DIR) -> tuple[Pipeline, dict]:
    """Train RandomForestRegressor on PriceUSD and save model + metadata."""
    print(f"Loading dataset from: {dataset_dir}")
    df = load_and_clean_dataset(dataset_dir)
    print(
        f"Cleaned dataset: {len(df):,} rows | "
        f"{df['Manufacturer'].nunique()} manufacturers | "
        f"{df.groupby(['Manufacturer', 'Model']).ngroups} manufacturer-model pairs"
    )

    X = df[FEATURES]
    y_usd = df["PriceUSD"].to_numpy(dtype=float)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_usd, test_size=0.2, random_state=42
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", min_frequency=2),
                CATEGORICAL_FEATURES,
            ),
            ("num", "passthrough", NUMERIC_FEATURES),
        ]
    )

    rf = RandomForestRegressor(
        n_estimators=80,
        max_depth=28,
        min_samples_leaf=3,
        max_features=0.6,
        random_state=42,
        n_jobs=-1,
    )

    model = Pipeline(steps=[("preprocessor", preprocessor), ("regressor", rf)])

    print("Training Random Forest model...")
    model.fit(X_train, y_train)

    preds_usd = np.clip(model.predict(X_test), 0, None)
    preds_inr = preds_usd * USD_TO_INR
    y_test_inr = y_test * USD_TO_INR

    mae_usd = float(mean_absolute_error(y_test, preds_usd))
    mae_inr = float(mean_absolute_error(y_test_inr, preds_inr))
    rmse_inr = float(root_mean_squared_error(y_test_inr, preds_inr))
    r2_val = float(r2_score(y_test_inr, preds_inr))
    r2_log_val = float(r2_score(np.log1p(y_test), np.log1p(preds_usd)))

    joblib.dump(model, MODEL_PATH, compress=3)
    metadata = build_metadata(
        df=df,
        mae_inr=mae_inr,
        mae_usd=mae_usd,
        rmse_inr=rmse_inr,
        r2_score_val=r2_val,
        r2_log_val=r2_log_val,
        train_rows=len(X_train),
        test_rows=len(X_test),
    )
    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    size_mb = MODEL_PATH.stat().st_size / (1024 * 1024)
    print(f"Saved model:    {MODEL_PATH} ({size_mb:.2f} MB)")
    print(f"Saved metadata: {METADATA_PATH}")
    print(
        f"Test Metrics -> R2: {r2_val:.4f} | R2 (log): {r2_log_val:.4f} | "
        f"MAE: Rs. {mae_inr:,.0f} (${mae_usd:,.0f}) | RMSE: Rs. {rmse_inr:,.0f}"
    )
    return model, metadata


if __name__ == "__main__":
    train_and_save()
