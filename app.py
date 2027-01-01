from __future__ import annotations

from datetime import datetime
import json
import math
import os
from pathlib import Path
import pickle
from typing import Any

from flask import Flask, jsonify, render_template, request
from flask_cors import CORS
import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
RF_MODEL_PATH = BASE_DIR / "car_price_rf_model.joblib"
RF_METADATA_PATH = BASE_DIR / "car_price_rf_metadata.json"
LEGACY_MODEL_PATH = BASE_DIR / "car_price_model.pkl"
LEGACY_METRICS_PATH = BASE_DIR / "model_metrics.json"
DEFAULT_PORT = int(os.environ.get("PORT", 5000))

app = Flask(__name__)
CORS(app, resources={r"/*": {"origins": "*"}})


# ---------------------------------------------------------
# 1. FORMATTING HELPERS (INDIAN RUPEES)
# ---------------------------------------------------------
def format_inr(amount: float | int) -> str:
    """Format a numeric amount using the Indian numbering system (e.g. ₹12,45,000)."""
    rounded = int(round(float(amount)))
    negative = rounded < 0
    s = str(abs(rounded))
    if len(s) > 3:
        last_three = s[-3:]
        rest = s[:-3]
        groups = []
        while len(rest) > 2:
            groups.insert(0, rest[-2:])
            rest = rest[:-2]
        if rest:
            groups.insert(0, rest)
        formatted = ",".join(groups) + "," + last_three
    else:
        formatted = s
    return f"-₹{formatted}" if negative else f"₹{formatted}"


def format_inr_lakhs(amount: float | int) -> str:
    """Format an INR amount in Lakhs or Crores."""
    val = float(amount)
    if val >= 10_000_000:
        return f"₹{val / 10_000_000:.2f} Crore"
    if val >= 100_000:
        return f"₹{val / 100_000:.2f} Lakh"
    return format_inr(val)


app.jinja_env.filters["inr"] = format_inr
app.jinja_env.filters["inr_lakhs"] = format_inr_lakhs


# ---------------------------------------------------------
# 2. DEMO CAR LISTINGS
# ---------------------------------------------------------
CARS = [
    {
        "id": 1,
        "brand": "Maruti Suzuki",
        "model": "Swift VXi",
        "year": 2021,
        "km": 28000,
        "fuel": "Petrol",
        "transmission": "Manual",
        "price": 620000,
        "owner": "First",
        "image": "https://images.unsplash.com/photo-1583121274602-3e2820c69888?w=1000",
    },
    {
        "id": 2,
        "brand": "Hyundai",
        "model": "i20 Sportz",
        "year": 2020,
        "km": 35000,
        "fuel": "Petrol",
        "transmission": "Manual",
        "price": 650000,
        "owner": "First",
        "image": "https://images.unsplash.com/photo-1552519507-da3b142c6e3d?w=1000",
    },
    {
        "id": 3,
        "brand": "Tata",
        "model": "Nexon XZ+",
        "year": 2022,
        "km": 19000,
        "fuel": "Diesel",
        "transmission": "Manual",
        "price": 980000,
        "owner": "First",
        "image": "https://images.unsplash.com/photo-1492144534655-ae79c964c9d7?w=1000",
    },
    {
        "id": 4,
        "brand": "Honda",
        "model": "City V",
        "year": 2019,
        "km": 42000,
        "fuel": "Petrol",
        "transmission": "Automatic",
        "price": 850000,
        "owner": "Second",
        "image": "https://images.unsplash.com/photo-1503376780353-7e6692767b70?w=1000",
    },
    {
        "id": 5,
        "brand": "Toyota",
        "model": "Glanza G",
        "year": 2023,
        "km": 12000,
        "fuel": "Petrol",
        "transmission": "Manual",
        "price": 820000,
        "owner": "First",
        "image": "https://images.unsplash.com/photo-1549317661-bd32c8ce0db2?w=1000",
    },
    {
        "id": 6,
        "brand": "Mahindra",
        "model": "XUV300 W8",
        "year": 2021,
        "km": 31000,
        "fuel": "Diesel",
        "transmission": "Manual",
        "price": 920000,
        "owner": "First",
        "image": "https://images.unsplash.com/photo-1519641471654-76ce0107ad1b?w=1000",
    },
]


# ---------------------------------------------------------
# 3. LOAD TRAINED RANDOM FOREST MODEL & METADATA
# ---------------------------------------------------------
def load_rf_artifacts() -> tuple[Any, dict[str, Any]]:
    """Load the trained Random Forest model and dropdown metadata."""
    if not RF_MODEL_PATH.exists() or not RF_METADATA_PATH.exists():
        raise FileNotFoundError(
            f"Trained model artifacts not found at {RF_MODEL_PATH}. "
            "Run 'python train_archive_model.py' first."
        )

    loaded_model = joblib.load(RF_MODEL_PATH)
    if not hasattr(loaded_model, "predict"):
        raise TypeError(
            f"Loaded object from {RF_MODEL_PATH.name} does not implement predict()."
        )

    with open(RF_METADATA_PATH, "r", encoding="utf-8") as meta_file:
        metadata = json.load(meta_file)

    return loaded_model, metadata


def load_legacy_model_info() -> dict[str, Any]:
    """Check that the original synthetic model remains preserved on disk."""
    info: dict[str, Any] = {
        "preserved": LEGACY_MODEL_PATH.exists(),
        "model_file": LEGACY_MODEL_PATH.name,
    }
    if LEGACY_METRICS_PATH.exists():
        try:
            with open(LEGACY_METRICS_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            info["model_mae"] = data.get("model_mae")
            info["dataset_rows"] = data.get("dataset_rows")
        except (OSError, json.JSONDecodeError):
            pass
    return info


model, METADATA = load_rf_artifacts()
LEGACY_INFO = load_legacy_model_info()

MANUFACTURERS: list[str] = METADATA["manufacturers"]
POPULAR_MANUFACTURERS: list[str] = METADATA.get("popular_manufacturers", [])
MANUFACTURER_MODELS: dict[str, list[str]] = METADATA["manufacturer_models"]
MODEL_DEFAULTS: dict[str, dict[str, dict[str, Any]]] = METADATA.get("model_defaults", {})
FUELS: list[str] = METADATA["fuels"]
TRANSMISSIONS: list[str] = METADATA["transmissions"]
RANGES: dict[str, int] = METADATA["ranges"]
USD_TO_INR: float = float(METADATA.get("usd_to_inr", 84.0))
METRICS: dict[str, Any] = METADATA.get("metrics", {})
DATASET_ROWS: int = int(METADATA.get("dataset_rows", 0))
MODEL_MAE_INR: float | None = METRICS.get("mae_inr")

DEFAULT_MANUFACTURER = (
    "Toyota" if "Toyota" in MANUFACTURER_MODELS else MANUFACTURERS[0]
)
DEFAULT_MODEL = (
    "Camry"
    if "Camry" in MANUFACTURER_MODELS.get(DEFAULT_MANUFACTURER, [])
    else MANUFACTURER_MODELS[DEFAULT_MANUFACTURER][0]
)

print("Car Selling Website started.")
print(f"Loaded Random Forest model: {RF_MODEL_PATH.name}")
print(
    f"Dataset coverage: {DATASET_ROWS:,} rows | {len(MANUFACTURERS)} manufacturers | "
    f"{sum(len(v) for v in MANUFACTURER_MODELS.values()):,} car models"
)
if MODEL_MAE_INR is not None:
    print(
        f"Model Test R2: {METRICS.get('r2')} | Test MAE: {format_inr(MODEL_MAE_INR)} "
        f"(USD->INR rate: {USD_TO_INR})"
    )
print(f"Legacy model preserved ({LEGACY_MODEL_PATH.name}): {LEGACY_INFO['preserved']}")
print(f"Backend URL: http://127.0.0.1:{DEFAULT_PORT}")


# ---------------------------------------------------------
# 4. VALIDATION AND PREDICTION HELPERS
# ---------------------------------------------------------
def parse_int_field(raw_value: Any, field_label: str) -> int:
    """Parse an integer input field while rejecting booleans, NaN, inf, and blanks."""
    if raw_value is None or isinstance(raw_value, bool):
        raise ValueError(f"Please enter a valid {field_label}.")
    cleaned = str(raw_value).strip().replace(",", "")
    if not cleaned:
        raise ValueError(f"Please enter a valid {field_label}.")
    try:
        numeric = float(cleaned)
    except ValueError as exc:
        raise ValueError(f"Please enter a valid {field_label}.") from exc
    if not math.isfinite(numeric):
        raise ValueError(f"Please enter a valid {field_label}.")
    if not numeric.is_integer():
        raise ValueError(f"Please enter a whole number for {field_label}.")
    return int(numeric)


def first_non_empty(payload: dict[str, Any], *keys: str) -> Any:
    """Return the first present non-None value matching any alias key."""
    for key in keys:
        if key in payload and payload[key] is not None:
            return payload[key]
    return None


def match_case_insensitive(value: str, options: list[str]) -> str | None:
    """Return canonical option string matching value case-insensitively."""
    needle = value.strip().lower()
    if not needle:
        return None
    for opt in options:
        if opt.lower() == needle:
            return opt
    return None


def get_default_form() -> dict[str, Any]:
    """Build sensible default form values from dataset statistics."""
    defaults = MODEL_DEFAULTS.get(DEFAULT_MANUFACTURER, {}).get(DEFAULT_MODEL, {})
    return {
        "manufacturer": DEFAULT_MANUFACTURER,
        "model": DEFAULT_MODEL,
        "year": str(defaults.get("year", 2018)),
        "mileage": str(defaults.get("mileage", 85000)),
        "engine_volume": str(defaults.get("engine_volume", 2500)),
        "fuel": defaults.get("fuel", FUELS[0]),
        "transmission": defaults.get("transmission", TRANSMISSIONS[0]),
        "airbags": str(defaults.get("airbags", 8)),
    }


def validate_and_predict(payload: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Validate incoming car fields and return (prediction_dict, normalized_inputs)."""
    raw_man = str(first_non_empty(payload, "manufacturer", "brand", "man_name") or "")
    raw_model = str(first_non_empty(payload, "model", "car_model", "model_name") or "")
    raw_fuel = str(first_non_empty(payload, "fuel", "fuel_type") or "")
    raw_trans = str(first_non_empty(payload, "transmission", "gear_type") or "")

    manufacturer = match_case_insensitive(raw_man, MANUFACTURERS)
    if manufacturer is None:
        raise ValueError("Please select a valid manufacturer.")

    available_models = MANUFACTURER_MODELS.get(manufacturer, [])
    car_model = match_case_insensitive(raw_model, available_models)
    if car_model is None:
        raise ValueError(f"Please select a valid car model for {manufacturer}.")

    fuel = match_case_insensitive(raw_fuel, FUELS)
    if fuel is None:
        raise ValueError("Please select a valid fuel type.")

    transmission = match_case_insensitive(raw_trans, TRANSMISSIONS)
    if transmission is None:
        raise ValueError("Please select a valid transmission.")

    year = parse_int_field(
        first_non_empty(payload, "year", "prod_year"), "manufacturing year"
    )
    mileage = parse_int_field(
        first_non_empty(payload, "mileage", "km", "kilometers", "car_run_km"),
        "mileage (km driven)",
    )
    engine_volume = parse_int_field(
        first_non_empty(payload, "engine_volume", "engine", "engine_cc"),
        "engine volume (cc)",
    )
    airbags = parse_int_field(
        first_non_empty(payload, "airbags", "num_airbags"), "number of airbags"
    )

    year_min = RANGES.get("year_min", 1990)
    year_max = max(RANGES.get("year_max", 2025), datetime.now().year)
    if year < year_min or year > year_max:
        raise ValueError(f"Enter a manufacturing year between {year_min} and {year_max}.")

    if mileage < 0 or mileage > RANGES.get("mileage_max", 1000000):
        raise ValueError("Enter mileage between 0 and 10,00,000 km.")

    if fuel == "Electric":
        if engine_volume < 0 or engine_volume > 8000:
            raise ValueError("For Electric vehicles, enter engine volume between 0 and 8000 cc (use 0 cc for EVs).")
    else:
        if engine_volume < 600 or engine_volume > 8000:
            raise ValueError("Enter engine volume between 600 and 8000 cc (e.g., 1500 for 1.5 L, 2000 for 2.0 L).")

    if airbags < 0 or airbags > 12:
        raise ValueError("Enter number of airbags between 0 and 12.")

    input_df = pd.DataFrame(
        [
            {
                "Manufacturer": manufacturer,
                "Model": car_model,
                "Fuel": fuel,
                "Transmission": transmission,
                "Year": year,
                "Mileage": mileage,
                "EngineVolume": engine_volume,
                "Airbags": airbags,
            }
        ]
    )

    pred_usd = max(500.0, float(model.predict(input_df)[0]))
    raw_inr = pred_usd * USD_TO_INR
    predicted_inr = max(10000, int(round(raw_inr / 1000) * 1000))

    normalized_inputs = {
        "manufacturer": manufacturer,
        "model": car_model,
        "year": year,
        "mileage": mileage,
        "engine_volume": engine_volume,
        "fuel": fuel,
        "transmission": transmission,
        "airbags": airbags,
    }
    prediction = {
        "predicted_price": predicted_inr,
        "formatted_price": format_inr(predicted_inr),
        "formatted_lakhs": format_inr_lakhs(predicted_inr),
        "predicted_price_usd": int(round(pred_usd)),
        "usd_to_inr": USD_TO_INR,
        "currency": "INR",
    }
    return prediction, normalized_inputs


def wants_json_response() -> bool:
    """Return True if the request targets a JSON API endpoint or expects JSON."""
    if request.path.startswith("/api/"):
        return True
    if request.is_json:
        return True
    best = request.accept_mimetypes.best_match(["application/json", "text/html"])
    return best == "application/json" and (
        request.accept_mimetypes[best] > request.accept_mimetypes["text/html"]
    )


# ---------------------------------------------------------
# 5. ERROR HANDLERS
# ---------------------------------------------------------
@app.errorhandler(404)
def handle_404(_error):
    if wants_json_response():
        return jsonify({"success": False, "error": "Endpoint not found."}), 404
    return render_template("not_found.html"), 404


@app.errorhandler(405)
def handle_405(_error):
    if wants_json_response():
        return jsonify({"success": False, "error": "HTTP method not allowed."}), 405
    return render_template("not_found.html"), 405


@app.errorhandler(500)
def handle_500(_error):
    if wants_json_response():
        return jsonify({"success": False, "error": "Internal server error."}), 500
    return render_template("not_found.html"), 500


# ---------------------------------------------------------
# 6. WEBSITE & API ROUTES
# ---------------------------------------------------------
@app.route("/health", methods=["GET"])
def health():
    return jsonify(
        {
            "status": "ok",
            "model_loaded": model is not None,
            "model_file": RF_MODEL_PATH.name,
            "model_type": "RandomForestRegressor",
            "dataset_rows": DATASET_ROWS,
            "manufacturer_count": len(MANUFACTURERS),
            "model_pair_count": sum(len(v) for v in MANUFACTURER_MODELS.values()),
            "currency": "INR",
            "usd_to_inr": USD_TO_INR,
            "metrics": METRICS,
            "model_mae": MODEL_MAE_INR,
            "legacy_model_preserved": LEGACY_INFO["preserved"],
            "legacy_model_file": LEGACY_INFO["model_file"],
            "backend_url": request.host_url.rstrip("/"),
        }
    )


@app.route("/api/options", methods=["GET"])
def api_options():
    return jsonify(
        {
            "success": True,
            "manufacturers": MANUFACTURERS,
            "popular_manufacturers": POPULAR_MANUFACTURERS,
            "fuels": FUELS,
            "transmissions": TRANSMISSIONS,
            "ranges": {
                **RANGES,
                "year_max": max(RANGES.get("year_max", 2025), datetime.now().year),
            },
            "usd_to_inr": USD_TO_INR,
            "metrics": METRICS,
            "dataset_rows": DATASET_ROWS,
        }
    )


@app.route("/api/manufacturers", methods=["GET"])
def api_manufacturers():
    return jsonify(
        {
            "success": True,
            "manufacturers": MANUFACTURERS,
            "popular_manufacturers": POPULAR_MANUFACTURERS,
            "count": len(MANUFACTURERS),
        }
    )


@app.route("/api/models", methods=["GET"])
def api_models():
    raw_man = request.args.get("manufacturer", "").strip()
    if not raw_man:
        return jsonify(
            {"success": False, "error": "Query parameter 'manufacturer' is required."}
        ), 400

    manufacturer = match_case_insensitive(raw_man, MANUFACTURERS)
    if manufacturer is None:
        return jsonify(
            {"success": False, "error": f"Unknown manufacturer: '{raw_man}'."}
        ), 404

    return jsonify(
        {
            "success": True,
            "manufacturer": manufacturer,
            "models": MANUFACTURER_MODELS.get(manufacturer, []),
            "defaults": MODEL_DEFAULTS.get(manufacturer, {}),
        }
    )


@app.route("/")
def home():
    search = request.args.get("search", "").strip().lower()
    selected_fuel = request.args.get("fuel", "").strip()

    visible_cars = CARS
    if search:
        visible_cars = [
            car
            for car in visible_cars
            if search in (car["brand"] + " " + car["model"]).lower()
        ]
    if selected_fuel:
        visible_cars = [
            car
            for car in visible_cars
            if car["fuel"].lower() == selected_fuel.lower()
        ]

    return render_template(
        "index.html",
        cars=visible_cars,
        search=search,
        selected_fuel=selected_fuel,
        fuels=["Petrol", "Diesel", "CNG"],
    )


@app.route("/car/<int:car_id>")
def car_detail(car_id: int):
    car = next((item for item in CARS if item["id"] == car_id), None)
    if car is None:
        return render_template("not_found.html"), 404
    return render_template("car_detail.html", car=car)


def render_predict_page(
    *,
    form: dict[str, Any],
    result: dict[str, Any] | None = None,
    inputs: dict[str, Any] | None = None,
    error: str | None = None,
    status_code: int = 200,
):
    selected_man = match_case_insensitive(
        str(form.get("manufacturer") or ""), MANUFACTURERS
    ) or DEFAULT_MANUFACTURER
    selected_models = MANUFACTURER_MODELS.get(selected_man, [])
    selected_defaults = MODEL_DEFAULTS.get(selected_man, {})
    year_max = max(RANGES.get("year_max", 2025), datetime.now().year)

    other_manufacturers = [m for m in MANUFACTURERS if m not in POPULAR_MANUFACTURERS]

    return (
        render_template(
            "predict.html",
            result=result,
            inputs=inputs,
            error=error,
            form=form,
            selected_manufacturer=selected_man,
            available_models=selected_models,
            selected_defaults=selected_defaults,
            popular_manufacturers=POPULAR_MANUFACTURERS,
            other_manufacturers=other_manufacturers,
            manufacturers=MANUFACTURERS,
            fuels=FUELS,
            transmissions=TRANSMISSIONS,
            ranges={**RANGES, "year_max": year_max},
            metrics=METRICS,
            dataset_rows=DATASET_ROWS,
            usd_to_inr=USD_TO_INR,
            model_file=RF_MODEL_PATH.name,
        ),
        status_code,
    )


@app.route("/predict", methods=["GET", "POST"])
def predict():
    if request.method == "POST":
        if request.is_json:
            payload = request.get_json(silent=True)
            if not isinstance(payload, dict):
                return jsonify(
                    {
                        "success": False,
                        "error": "Invalid JSON payload. Send a JSON object with car details.",
                    }
                ), 400

            try:
                prediction, normalized = validate_and_predict(payload)
                return jsonify(
                    {
                        "success": True,
                        **prediction,
                        "inputs": normalized,
                        "model_file": RF_MODEL_PATH.name,
                        "model_mae": MODEL_MAE_INR,
                        "metrics": METRICS,
                        "dataset_rows": DATASET_ROWS,
                    }
                )
            except ValueError as exc:
                return jsonify({"success": False, "error": str(exc)}), 400
            except Exception as exc:
                app.logger.exception("Prediction failed")
                return jsonify(
                    {"success": False, "error": f"Prediction failed: {exc}"}
                ), 500

        # Non-JS standard HTML form submission fallback
        form = request.form.to_dict()
        try:
            prediction, normalized = validate_and_predict(form)
            return render_predict_page(
                form=form, result=prediction, inputs=normalized, error=None
            )
        except ValueError as exc:
            return render_predict_page(
                form=form, result=None, inputs=None, error=str(exc), status_code=400
            )
        except Exception as exc:
            app.logger.exception("Form prediction failed")
            return render_predict_page(
                form=form,
                result=None,
                inputs=None,
                error=f"Unable to estimate price right now: {exc}",
                status_code=500,
            )

    return render_predict_page(form=get_default_form())


@app.route("/about")
def about():
    return render_template(
        "about.html",
        dataset_rows=DATASET_ROWS,
        manufacturer_count=len(MANUFACTURERS),
        model_pair_count=sum(len(v) for v in MANUFACTURER_MODELS.values()),
        metrics=METRICS,
        usd_to_inr=USD_TO_INR,
        model_file=RF_MODEL_PATH.name,
        legacy_preserved=LEGACY_INFO["preserved"],
    )


if __name__ == "__main__":
    host = os.environ.get("HOST", "0.0.0.0" if os.environ.get("PORT") else "127.0.0.1")
    debug = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    app.run(host=host, port=DEFAULT_PORT, debug=debug)
