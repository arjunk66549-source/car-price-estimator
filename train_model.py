"""Train the car price estimation model and save it as car_price_model.pkl."""

from datetime import datetime, timezone
import json
from pathlib import Path
import pickle

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "car_price_model.pkl"
METRICS_PATH = BASE_DIR / "model_metrics.json"

BRANDS = ["Maruti Suzuki", "Hyundai", "Tata", "Honda", "Toyota", "Mahindra"]
FUELS = ["Petrol", "Diesel", "CNG"]
TRANSMISSIONS = ["Manual", "Automatic"]
OWNERS = ["First", "Second", "Third"]
FEATURES = ["Brand", "Year", "Kilometers", "Fuel", "Transmission", "Owner"]
CATEGORICAL_FEATURES = ["Brand", "Fuel", "Transmission", "Owner"]
NUMERIC_FEATURES = ["Year", "Kilometers"]


def create_demo_dataset(rows: int = 1200) -> pd.DataFrame:
    """Create the synthetic demonstration dataset for model training."""
    rng = np.random.default_rng(42)
    brand_base = {
        "Maruti Suzuki": 550000,
        "Hyundai": 650000,
        "Tata": 700000,
        "Honda": 750000,
        "Toyota": 800000,
        "Mahindra": 850000,
    }
    rows_data = []
    current_year = datetime.now().year

    for _ in range(rows):
        brand = str(rng.choice(BRANDS))
        year = int(rng.integers(2012, current_year + 1))
        km = int(rng.integers(5000, 160001))
        fuel = str(rng.choice(FUELS))
        transmission = str(rng.choice(TRANSMISSIONS))
        owner = str(rng.choice(OWNERS))

        age = current_year - year
        price = brand_base[brand] - age * 38000 - (km / 1000) * 1800
        price += 45000 if fuel == "Diesel" else 0
        price += 25000 if fuel == "CNG" else 0
        price += 55000 if transmission == "Automatic" else 0
        price -= {"First": 0, "Second": 35000, "Third": 70000}[owner]
        price += rng.normal(0, 45000)
        price = max(90000, int(price))

        rows_data.append(
            {
                "Brand": brand,
                "Year": year,
                "Kilometers": km,
                "Fuel": fuel,
                "Transmission": transmission,
                "Owner": owner,
                "Price": price,
            }
        )

    return pd.DataFrame(rows_data)


def train_and_save(rows: int = 1200) -> tuple[Pipeline, float]:
    """Train the RandomForestRegressor pipeline and save car_price_model.pkl."""
    df = create_demo_dataset(rows=rows)

    preprocessor = ColumnTransformer(
        transformers=[
            ("categories", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
            ("numbers", "passthrough", NUMERIC_FEATURES),
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "regressor",
                RandomForestRegressor(
                    n_estimators=180,
                    random_state=42,
                    min_samples_leaf=2,
                ),
            ),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        df[FEATURES], df["Price"], test_size=0.2, random_state=42
    )
    model.fit(X_train, y_train)
    test_predictions = model.predict(X_test)
    model_mae = float(mean_absolute_error(y_test, test_predictions))

    with open(MODEL_PATH, "wb") as model_file:
        pickle.dump(model, model_file)

    metrics = {
        "model_file": MODEL_PATH.name,
        "model_mae": round(model_mae, 2),
        "dataset_rows": rows,
        "features": FEATURES,
        "brands": BRANDS,
        "fuels": FUELS,
        "transmissions": TRANSMISSIONS,
        "owners": OWNERS,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "note": "Trained on synthetic demonstration data.",
    }
    with open(METRICS_PATH, "w", encoding="utf-8") as metrics_file:
        json.dump(metrics, metrics_file, indent=2)

    print(f"Saved trained model to: {MODEL_PATH}")
    print(f"Saved model metrics to: {METRICS_PATH}")
    print(f"Test MAE: Rs. {model_mae:,.0f}")
    return model, model_mae


if __name__ == "__main__":
    train_and_save()
