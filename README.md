# Car Price Estimator (DriveHub)

A Flask + Scikit-learn web application that estimates used car resale prices in India via a JSON API (`POST /predict`) and responsive web interface.

## Features
- Trained `RandomForestRegressor` pipeline loaded from `car_price_model.pkl` (test MAE: ₹42,637 on synthetic demonstration data).
- REST JSON API (`POST /predict`) with full input validation and HTML form fallback.
- CORS enabled across all routes (`flask-cors`).
- Health endpoint (`GET /health`) reporting server status, model load state, and MAE.
- Ready for local Windows production serving (`start_server.bat` with Waitress) and cloud deployment on **Render** (`render.yaml`) or **Railway** (`Procfile`).

## Local Setup

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
python train_model.py   # generates car_price_model.pkl & model_metrics.json
python app.py
```

Open `http://127.0.0.1:5000/predict` (or double-click `start_server.bat` on Windows).

## API Endpoints

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/` | Car marketplace home page |
| `GET` | `/car/<id>` | Car detail page |
| `GET` | `/predict` | Price estimation web UI |
| `POST` | `/predict` | JSON prediction endpoint (also supports form submissions) |
| `GET` | `/health` | Health and model load status |
| `GET` | `/about` | Project overview |

### Example `POST /predict` Request

```json
{
  "brand": "Hyundai",
  "year": 2021,
  "km": 25000,
  "fuel": "Petrol",
  "transmission": "Manual",
  "owner": "First"
}
```

## Deploy to Render / Railway
- **Render:** Create a new **Blueprint** from this repository — `render.yaml` configures build, start, and `/health` automatically.
- **Railway:** Deploy from GitHub — `Procfile` configures Gunicorn binding `0.0.0.0:$PORT`.

> **Note:** `car_price_model.pkl` is trained on the synthetic demonstration dataset in `train_model.py`. Replace `create_demo_dataset()` with a genuine dataset and re-run `python train_model.py` for real-world valuations.
