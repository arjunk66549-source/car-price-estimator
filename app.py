from datetime import datetime
import json
import os
from pathlib import Path
import pickle

from flask import Flask, jsonify, render_template, request
from flask_cors import CORS
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "car_price_model.pkl"
METRICS_PATH = BASE_DIR / "model_metrics.json"
DEFAULT_PORT = int(os.environ.get("PORT", 5000))

BRANDS = ["Maruti Suzuki", "Hyundai", "Tata", "Honda", "Toyota", "Mahindra"]
FUELS = ["Petrol", "Diesel", "CNG"]
TRANSMISSIONS = ["Manual", "Automatic"]
OWNERS = ["First", "Second", "Third"]

app = Flask(__name__)
CORS(app, resources={r"/*": {"origins": "*"}})

# ---------------------------------------------------------
# 1. DEMO CAR LISTINGS
# Replace these sample listings with real, verified cars
# before publishing the website.
# ---------------------------------------------------------
CARS = [
    {"id": 1, "brand": "Maruti Suzuki", "model": "Swift VXi", "year": 2021,
     "km": 28000, "fuel": "Petrol", "transmission": "Manual", "price": 620000,
     "owner": "First", "image": "https://images.unsplash.com/photo-1583121274602-3e2820c69888?w=1000"},
    {"id": 2, "brand": "Hyundai", "model": "i20 Sportz", "year": 2020,
     "km": 35000, "fuel": "Petrol", "transmission": "Manual", "price": 650000,
     "owner": "First", "image": "https://images.unsplash.com/photo-1552519507-da3b142c6e3d?w=1000"},
    {"id": 3, "brand": "Tata", "model": "Nexon XZ+", "year": 2022,
     "km": 19000, "fuel": "Diesel", "transmission": "Manual", "price": 980000,
     "owner": "First", "image": "https://images.unsplash.com/photo-1492144534655-ae79c964c9d7?w=1000"},
    {"id": 4, "brand": "Honda", "model": "City V", "year": 2019,
     "km": 42000, "fuel": "Petrol", "transmission": "Automatic", "price": 850000,
     "owner": "Second", "image": "https://images.unsplash.com/photo-1503376780353-7e6692767b70?w=1000"},
    {"id": 5, "brand": "Toyota", "model": "Glanza G", "year": 2023,
     "km": 12000, "fuel": "Petrol", "transmission": "Manual", "price": 820000,
     "owner": "First", "image": "https://images.unsplash.com/photo-1549317661-bd32c8ce0db2?w=1000"},
    {"id": 6, "brand": "Mahindra", "model": "XUV300 W8", "year": 2021,
     "km": 31000, "fuel": "Diesel", "transmission": "Manual", "price": 920000,
     "owner": "First", "image": "https://images.unsplash.com/photo-1519641471654-76ce0107ad1b?w=1000"},
]


# ---------------------------------------------------------
# 2. LOAD THE TRAINED ML MODEL (car_price_model.pkl)
# ---------------------------------------------------------
def load_model():
    """Load the trained scikit-learn model from car_price_model.pkl."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found at {MODEL_PATH}. Run 'python train_model.py' first."
        )

    with open(MODEL_PATH, "rb") as model_file:
        loaded = pickle.load(model_file)

    if isinstance(loaded, dict) and "model" in loaded:
        return loaded["model"]

    if not hasattr(loaded, "predict"):
        raise TypeError(
            f"Loaded object from {MODEL_PATH.name} does not implement a predict() method."
        )

    return loaded


def load_model_mae():
    """Load saved test MAE from model_metrics.json if available."""
    if not METRICS_PATH.exists():
        return None
    try:
        with open(METRICS_PATH, "r", encoding="utf-8") as metrics_file:
            data = json.load(metrics_file)
        value = data.get("model_mae")
        return float(value) if value is not None else None
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return None


model = load_model()
model_mae = load_model_mae()

print("Car Selling Website started.")
print(f"Loaded ML model from: {MODEL_PATH}")
if model_mae is not None:
    print(f"Model Test MAE: Rs. {model_mae:,.0f}")
print(f"Backend URL: http://127.0.0.1:{DEFAULT_PORT}")


# ---------------------------------------------------------
# 3. VALIDATION AND PREDICTION HELPER
# ---------------------------------------------------------
def parse_int_field(raw_value, field_label):
    """Parse an integer input field while rejecting booleans and empty values."""
    if raw_value is None or isinstance(raw_value, bool):
        raise ValueError(f"Please enter a valid {field_label}.")
    cleaned = str(raw_value).strip().replace(",", "")
    if not cleaned:
        raise ValueError(f"Please enter a valid {field_label}.")
    try:
        numeric = float(cleaned)
    except ValueError as exc:
        raise ValueError(f"Please enter a valid {field_label}.") from exc
    if not numeric.is_integer():
        raise ValueError(f"Please enter a whole number for {field_label}.")
    return int(numeric)


def validate_and_predict(payload):
    """Validate incoming car fields and return (predicted_price, normalized_inputs)."""
    current_year = datetime.now().year

    brand = str(payload.get("brand", "")).strip()
    fuel = str(payload.get("fuel", "")).strip()
    transmission = str(payload.get("transmission", "")).strip()
    owner = str(payload.get("owner", "")).strip()
    year = parse_int_field(payload.get("year"), "manufacturing year")
    km = parse_int_field(payload.get("km"), "kilometers driven")

    if brand not in BRANDS:
        raise ValueError("Please choose a valid car brand.")
    if fuel not in FUELS:
        raise ValueError("Please choose a valid fuel type.")
    if transmission not in TRANSMISSIONS:
        raise ValueError("Please choose a valid transmission.")
    if owner not in OWNERS:
        raise ValueError("Please choose a valid owner type.")
    if year < 1990 or year > current_year:
        raise ValueError(f"Enter a manufacturing year between 1990 and {current_year}.")
    if km < 0 or km > 1000000:
        raise ValueError("Enter kilometers between 0 and 1,000,000.")

    input_data = pd.DataFrame([{
        "Brand": brand,
        "Year": year,
        "Kilometers": km,
        "Fuel": fuel,
        "Transmission": transmission,
        "Owner": owner,
    }])

    raw_price = float(model.predict(input_data)[0])
    predicted_price = max(0, round(raw_price / 1000) * 1000)

    normalized_inputs = {
        "brand": brand,
        "year": year,
        "km": km,
        "fuel": fuel,
        "transmission": transmission,
        "owner": owner,
    }
    return predicted_price, normalized_inputs


# ---------------------------------------------------------
# 4. WEBSITE & API ROUTES
# ---------------------------------------------------------
@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "model_loaded": model is not None,
        "model_file": MODEL_PATH.name,
        "model_mae": model_mae,
        "backend_url": request.host_url.rstrip("/"),
    })


@app.route("/")
def home():
    search = request.args.get("search", "").strip().lower()
    selected_fuel = request.args.get("fuel", "").strip()

    visible_cars = CARS
    if search:
        visible_cars = [
            car for car in visible_cars
            if search in (car["brand"] + " " + car["model"]).lower()
        ]
    if selected_fuel:
        visible_cars = [car for car in visible_cars if car["fuel"] == selected_fuel]

    return render_template(
        "index.html", cars=visible_cars, search=search, selected_fuel=selected_fuel
    )


@app.route("/car/<int:car_id>")
def car_detail(car_id):
    car = next((item for item in CARS if item["id"] == car_id), None)
    if car is None:
        return render_template("not_found.html"), 404
    return render_template("car_detail.html", car=car)


@app.route("/predict", methods=["GET", "POST"])
def predict():
    if request.method == "POST":
        # Handle JSON API requests from fetch / external frontends
        if request.is_json:
            payload = request.get_json(silent=True)
            if not isinstance(payload, dict):
                return jsonify({
                    "success": False,
                    "error": "Invalid JSON payload. Send a JSON object with car details.",
                }), 400

            try:
                predicted_price, normalized = validate_and_predict(payload)
                return jsonify({
                    "success": True,
                    "predicted_price": predicted_price,
                    "formatted_price": f"₹{predicted_price:,.0f}",
                    "currency": "INR",
                    "inputs": normalized,
                    "model_mae": model_mae,
                })
            except ValueError as exc:
                return jsonify({"success": False, "error": str(exc)}), 400
            except Exception as exc:
                app.logger.exception("Prediction failed")
                return jsonify({"success": False, "error": f"Prediction failed: {exc}"}), 500

        # Handle standard HTML form submissions (non-JS fallback)
        form = request.form.to_dict()
        result = None
        error = None
        try:
            result, _ = validate_and_predict(form)
        except ValueError as exc:
            error = str(exc)
        except Exception as exc:
            app.logger.exception("Form prediction failed")
            error = f"Unable to estimate price right now: {exc}"

        return render_template(
            "predict.html",
            result=result,
            error=error,
            form=form,
            current_year=datetime.now().year,
            model_mae=model_mae,
            brands=BRANDS,
            fuels=FUELS,
            transmissions=TRANSMISSIONS,
            owners=OWNERS,
        )

    return render_template(
        "predict.html",
        result=None,
        error=None,
        form={},
        current_year=datetime.now().year,
        model_mae=model_mae,
        brands=BRANDS,
        fuels=FUELS,
        transmissions=TRANSMISSIONS,
        owners=OWNERS,
    )


@app.route("/about")
def about():
    return render_template("about.html")


if __name__ == "__main__":
    host = os.environ.get("HOST", "0.0.0.0" if os.environ.get("PORT") else "127.0.0.1")
    debug = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    app.run(host=host, port=DEFAULT_PORT, debug=debug)
