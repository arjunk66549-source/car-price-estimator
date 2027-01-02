# Used Car Price Estimator (DriveHub)

A responsive Flask + Scikit-learn web application that predicts used car resale prices in **Indian Rupees (₹)** using a trained **Random Forest** regression model (`59,028` passenger car listings, `91` manufacturers, `1,316` manufacturer-model pairs). Works seamlessly on both **mobile phones** and **laptops**.

## Deploy 24/7 (Works on Every Mobile & Laptop)

Deploy free to **Render** using the included `render.yaml` Blueprint (automatically downloads the trained model from GitHub Releases and runs with 1 worker / 4 threads to fit safely inside Render's 512 MB free tier):

https://render.com/deploy?repo=https://github.com/arjunk66549-source/car-price-estimator

- **Build command:** `pip install -r requirements.txt && python download_model.py`
- **Start command:** `gunicorn app:app --bind 0.0.0.0:$PORT --workers 1 --threads 4 --timeout 120`
- **Health check:** `/health`

> Note: Render's free tier may spin down after ~15 minutes of inactivity and take ~30–50 seconds to wake on the first request.

## Model Details

- **Algorithm:** `RandomForestRegressor` (`n_estimators=80`, `max_depth=28`, `min_samples_leaf=3`, `max_features=0.6`) with `OneHotEncoder`
- **Features (8):** `Manufacturer`, `Model`, `Year`, `Mileage`, `EngineVolume`, `Fuel`, `Transmission`, `Airbags`
- **Model file:** `car_price_rf_model.joblib` (`20.22 MB`, hosted on GitHub Release `v1.0.0`)
- **Test Metrics:** `R² = 0.6790`, `MAE = ₹2,81,349` (`$3,349` USD converted at `₹84/USD`), `RMSE = ₹6,31,425`
- **Legacy model preserved:** Original synthetic `car_price_model.pkl` / `model_metrics.json` / `train_model.py` are untouched.

## API Endpoints

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/` | Car marketplace home page (INR formatting) |
| `GET` | `/car/<id>` | Car detail page |
| `GET` | `/predict` | Mobile & desktop prediction UI with cascading dropdowns |
| `POST` | `/predict` | JSON prediction endpoint (also supports HTML form fallback) |
| `GET` | `/api/options` | Manufacturers, fuels, transmissions, ranges, metrics |
| `GET` | `/api/manufacturers` | List of manufacturers + popular manufacturers |
| `GET` | `/api/models?manufacturer=<name>` | Models and typical defaults for a manufacturer |
| `GET` | `/health` | Health, active model, metrics, and dataset summary |
| `GET` | `/about` | Project overview |

### Example `POST /predict` Request

```json
{
  "manufacturer": "Toyota",
  "model": "Camry",
  "year": 2019,
  "mileage": 65000,
  "engine_volume": 2500,
  "fuel": "Petrol",
  "transmission": "Automatic",
  "airbags": 8
}
```

## Local Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python download_model.py   # downloads car_price_rf_model.joblib from GitHub Release v1.0.0
python app.py              # or double-click start_server.bat
```

Open `http://127.0.0.1:5000/predict`.
